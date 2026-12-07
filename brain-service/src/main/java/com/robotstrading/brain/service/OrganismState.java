package com.robotstrading.brain.service;

import com.robotstrading.brain.domain.Allocation;
import com.robotstrading.brain.domain.LifecycleStage;
import com.robotstrading.brain.domain.RegimeReading;
import com.robotstrading.brain.domain.RiskPolicy;
import com.robotstrading.brain.domain.StrategyView;
import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

/**
 * L'etat vivant de l'organisme : la population, le regime lu, le plan
 * de capital en vigueur.
 *
 * <p>C'est la seule verite que les robots MT5 et le tableau de bord
 * interrogent. La boucle Python la rafraichit a chaque cycle ; le
 * service, lui, decide de l'allocation et la diffuse.
 *
 * <p>L'etat est publie d'un bloc via un {@link AtomicReference} : un
 * lecteur voit toujours une photo coherente, jamais une population a
 * moitie remplacee.
 */
@Service
public class OrganismState {

    private static final Logger log = LoggerFactory.getLogger(OrganismState.class);

    /** Photo complete et immuable de l'organisme a un instant. */
    public record Snapshot(
            List<StrategyView> population,
            RegimeReading regime,
            Allocation allocation,
            RiskPolicy policy,
            double totalCapital,
            Instant updatedAt,
            long cycleCount) {

        public Snapshot {
            population = population == null ? List.of() : List.copyOf(population);
        }

        public Map<String, Long> populationByStage() {
            Map<String, Long> counts = new LinkedHashMap<>();
            for (LifecycleStage stage : LifecycleStage.values()) {
                counts.put(stage.wireName(),
                        population.stream().filter(s -> s.stage() == stage).count());
            }
            return counts;
        }

        /** Vrai tant qu'aucun cycle n'a alimente le service. */
        public boolean isEmpty() {
            return cycleCount == 0;
        }
    }

    private final AllocationService brain;
    private final AtomicReference<Snapshot> current;
    private final List<Consumer<Snapshot>> listeners = new ArrayList<>();

    public OrganismState(AllocationService brain) {
        this.brain = brain;
        this.current = new AtomicReference<>(new Snapshot(
                List.of(), null, null, RiskPolicy.defaults(), 100_000.0, Instant.now(), 0L));
    }

    public Snapshot snapshot() {
        return current.get();
    }

    /** S'abonner aux changements d'etat (utilise par la diffusion WebSocket). */
    public synchronized void onChange(Consumer<Snapshot> listener) {
        listeners.add(listener);
    }

    /**
     * Enregistre le resultat d'un cycle, recalcule l'allocation et
     * previent les abonnes.
     *
     * <p>Un plan qui ne s'equilibre pas n'est jamais publie : il est
     * journalise et l'ancien plan reste en vigueur. Appliquer une
     * allocation incoherente est pire que de ne rien changer.
     */
    public Snapshot ingest(List<StrategyView> population,
                           RegimeReading regime,
                           RiskPolicy policy,
                           double totalCapital) {

        RiskPolicy effective = policy != null ? policy : RiskPolicy.defaults();
        Allocation plan = brain.allocate(population, regime, effective, totalCapital);

        List<String> problems = plan.check();
        if (!problems.isEmpty()) {
            log.error("plan d'allocation incoherent, non applique : {}", problems);
            Snapshot kept = current.get();
            return kept;
        }

        Snapshot updated = new Snapshot(population, regime, plan, effective,
                totalCapital, Instant.now(), current.get().cycleCount() + 1);
        current.set(updated);

        log.info("cycle {} ingere : {} strategies, regime {}, investi {}%",
                updated.cycleCount(), population.size(),
                regime != null ? regime.regime().wireName() : "inconnu",
                Math.round(plan.investedFraction() * 100));

        notifyListeners(updated);
        return updated;
    }

    private void notifyListeners(Snapshot snapshot) {
        List<Consumer<Snapshot>> copy;
        synchronized (this) {
            copy = List.copyOf(listeners);
        }
        for (Consumer<Snapshot> listener : copy) {
            try {
                listener.accept(snapshot);
            } catch (RuntimeException exc) {
                // Un abonne en panne ne doit pas empecher les autres
                // d'etre servis, ni faire echouer l'ingestion.
                log.warn("un abonne a echoue : {}", exc.getMessage());
            }
        }
    }
}
