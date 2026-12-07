package com.robotstrading.brain.web;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.robotstrading.brain.domain.Allocation;
import com.robotstrading.brain.domain.MarketRegime;
import com.robotstrading.brain.domain.RegimeReading;
import com.robotstrading.brain.domain.RiskPolicy;
import com.robotstrading.brain.domain.StrategyView;
import com.robotstrading.brain.service.JournalReader;
import com.robotstrading.brain.service.OrganismState;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * L'interface du systeme nerveux.
 *
 * <p>La boucle Python pousse le resultat de chaque cycle sur
 * {@code POST /api/cycle}; les robots MT5 et le tableau de bord lisent
 * le plan de capital en vigueur sur {@code GET /api/allocation}.
 */
@RestController
@RequestMapping("/api")
public class BrainController {

    private final OrganismState state;
    private final JournalReader journal;

    public BrainController(OrganismState state, JournalReader journal) {
        this.state = state;
        this.journal = journal;
    }

    /** Ce que la boucle Python envoie a la fin d'un cycle. */
    public record CycleReport(
            @NotNull List<StrategyView> population,
            @NotNull RegimeReading regime,
            RiskPolicy policy,
            @JsonProperty("total_capital") Double totalCapital) {
    }

    @GetMapping("/health")
    public Map<String, Object> health() {
        OrganismState.Snapshot snapshot = state.snapshot();
        return Map.of(
                "status", "up",
                "cycles_ingested", snapshot.cycleCount(),
                "awaiting_first_cycle", snapshot.isEmpty(),
                "journal_path", journal.path().toString(),
                "journal_present", journal.exists());
    }

    @GetMapping("/state")
    public Map<String, Object> state() {
        OrganismState.Snapshot snapshot = state.snapshot();
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("awaiting_first_cycle", snapshot.isEmpty());
        body.put("cycle_count", snapshot.cycleCount());
        body.put("updated_at", snapshot.updatedAt());
        body.put("total_capital", snapshot.totalCapital());
        body.put("policy", snapshot.policy());
        body.put("regime", snapshot.regime());
        body.put("population_by_stage", snapshot.populationByStage());
        body.put("population", snapshot.population());
        body.put("allocation", snapshot.allocation());
        return body;
    }

    /**
     * Le plan de capital en vigueur.
     *
     * <p>Repond 503 tant qu'aucun cycle n'a eu lieu : mieux vaut dire
     * « je ne sais pas encore » qu'inventer une allocation par defaut
     * qu'un robot prendrait pour un ordre.
     */
    @GetMapping("/allocation")
    public ResponseEntity<?> allocation() {
        Allocation plan = state.snapshot().allocation();
        if (plan == null) {
            return ResponseEntity.status(503).body(Map.of(
                    "error", "aucun cycle n'a encore eu lieu",
                    "hint", "lancer `python3 -m darwin.run_cycle --publish`"));
        }
        return ResponseEntity.ok(plan);
    }

    @PostMapping("/cycle")
    public Map<String, Object> ingest(@Valid @RequestBody CycleReport report) {
        double capital = report.totalCapital() != null
                ? report.totalCapital()
                : state.snapshot().totalCapital();

        OrganismState.Snapshot updated = state.ingest(
                report.population(), report.regime(), report.policy(), capital);

        Allocation plan = updated.allocation();
        return Map.of(
                "accepted", true,
                "cycle_count", updated.cycleCount(),
                "invested_fraction", plan == null ? 0.0 : plan.investedFraction(),
                "cash_fraction", plan == null ? 1.0 : plan.cashFraction(),
                "slices", plan == null ? 0 : plan.slices().size(),
                "rationale", plan == null ? "" : plan.rationale());
    }

    @GetMapping("/journal")
    public Map<String, Object> journal(@RequestParam(defaultValue = "50") int limit) {
        List<Map<String, Object>> entries = journal.tail(limit);
        return Map.of(
                "path", journal.path().toString(),
                "present", journal.exists(),
                "count", entries.size(),
                "entries", entries);
    }

    /**
     * Les budgets de risque par regime : ce que le tableau de bord
     * affiche pour expliquer pourquoi l'exposition est ce qu'elle est.
     */
    @GetMapping("/regimes")
    public List<Map<String, Object>> regimes() {
        return java.util.Arrays.stream(MarketRegime.values())
                .map(regime -> Map.<String, Object>of(
                        "regime", regime.wireName(),
                        "label_fr", regime.labelFr()))
                .toList();
    }
}
