package com.robotstrading.brain.service;

import com.robotstrading.brain.domain.Allocation;
import com.robotstrading.brain.domain.AllocationSlice;
import com.robotstrading.brain.domain.Evaluation;
import com.robotstrading.brain.domain.MarketRegime;
import com.robotstrading.brain.domain.Numbers;
import com.robotstrading.brain.domain.RegimeReading;
import com.robotstrading.brain.domain.RiskPolicy;
import com.robotstrading.brain.domain.StrategyView;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;

/**
 * Le systeme nerveux : ou va le capital, et pourquoi.
 *
 * <p>Jumeau Java de {@code darwin/brain.py}. Les deux implementations
 * existent parce que la simulation tourne en Python et la production en
 * Java ; elles sont tenues en phase par les cas de
 * {@code darwin/conformance_cases.json}, que la suite de tests rejoue.
 * Toute regle modifiee ici doit l'etre la-bas, sinon le build casse.
 *
 * <p>Trois principes :
 * <ol>
 *   <li>Ce qu'on ignore ne merite pas de capital plein : une strategie
 *       sans historique dans le regime courant est financee avec prudence.</li>
 *   <li>Le budget de risque depend du regime, pas de l'enthousiasme.</li>
 *   <li>Ne rien investir est une decision, pas un echec.</li>
 * </ol>
 */
@Service
public class AllocationService {

    /**
     * Part maximale du capital investissable selon le regime.
     *
     * <p>Ce ne sont pas des previsions de rendement mais des budgets de
     * risque : en marche hache ou en crise, les correlations montent et
     * les couts d'execution explosent.
     */
    private static final Map<MarketRegime, Double> EXPOSURE_BUDGET =
            new EnumMap<>(Map.of(
                    MarketRegime.CALM_TREND, 0.90,
                    MarketRegime.CALM_RANGE, 0.60,
                    MarketRegime.VOLATILE_TREND, 0.55,
                    MarketRegime.VOLATILE_RANGE, 0.35,
                    MarketRegime.CRISIS, 0.10));

    /** Budget applique a un regime inconnu du tableau. */
    private static final double FALLBACK_BUDGET = 0.30;

    /** Une note et sa justification, en francais. */
    private record Score(double value, String reason) {
        boolean fundable() {
            return value > 0;
        }
    }

    /**
     * Part maximale investissable, compte tenu du regime et de la
     * nettete de sa lecture.
     */
    public double exposureBudget(RegimeReading reading, RiskPolicy policy) {
        double base = EXPOSURE_BUDGET.getOrDefault(reading.regime(), FALLBACK_BUDGET);
        double floor = policy.confidenceFloor();
        double scaled = base * (floor + (1.0 - floor) * reading.confidence());
        // Reduction exterieure appliquee a plein, bornee pour ne jamais gonfler.
        double multiplier = Math.min(1.0, Math.max(0.0, reading.exposureMultiplier()));
        scaled *= multiplier;
        return Numbers.round(Math.min(1.0, Math.max(0.0, scaled)), 4);
    }

    /**
     * Note une strategie pour le regime courant.
     *
     * <p>Les deux branches partent de la MEME grandeur, la fitness, le
     * regime n'agissant que comme multiplicateur. Les faire partir de
     * grandeurs differentes etait un piege : un rendement par regime
     * (0,20) compare a une fitness bornee par tangente hyperbolique
     * (0,68) faisait qu'une strategie jamais eprouvee ici obtenait
     * 0,68 x 0,35 = 0,24, donc plus qu'une strategie eprouvee a 0,20.
     */
    private Score score(StrategyView strategy, MarketRegime regime, RiskPolicy policy) {
        Evaluation latest = strategy.latest();
        if (latest == null || !latest.error().isEmpty()) {
            return new Score(0.0, "aucune evaluation exploitable");
        }
        if (!latest.isCredible()) {
            return new Score(0.0,
                    "preuves insuffisantes (%d trades)".formatted(latest.tradeCount()));
        }

        double fitness = latest.fitness();
        if (fitness <= 0) {
            return new Score(0.0, "fitness globale negative");
        }

        Double regimeReturn = latest.returnIn(regime);

        if (regimeReturn == null) {
            return new Score(fitness * policy.unknownRegimeDiscount(),
                    "jamais eprouvee en regime « %s » : fitness %.3f minoree"
                            .formatted(regime.labelFr(), fitness));
        }
        if (regimeReturn <= 0) {
            return new Score(0.0, "perd en regime « %s » (%+.2f%%)"
                    .formatted(regime.labelFr(), regimeReturn * 100));
        }

        int trades = latest.tradesByRegime().getOrDefault(regime.wireName(), 0);
        return new Score(fitness, "gagne %+.2f%% en regime « %s » sur %d trades"
                .formatted(regimeReturn * 100, regime.labelFr(), trades));
    }

    /** Construit le plan de capital. */
    public Allocation allocate(List<StrategyView> strategies,
                               RegimeReading reading,
                               RiskPolicy policy,
                               double totalCapital) {

        double budget = exposureBudget(reading, policy);

        List<StrategyView> eligible = strategies.stream()
                .filter(StrategyView::receivesRealCapital)
                .toList();

        if (eligible.isEmpty()) {
            return allCash(reading, totalCapital, budget,
                    "Aucune strategie en production : tout le capital reste en reserve. "
                    + "Les candidates et le paper trading continuent de courir sans "
                    + "argent reel.");
        }

        Map<StrategyView, Score> funded = new LinkedHashMap<>();
        List<String> rejected = new ArrayList<>();
        for (StrategyView strategy : eligible) {
            Score result = score(strategy, reading.regime(), policy);
            if (result.fundable()) {
                funded.put(strategy, result);
            } else {
                rejected.add("%s : %s".formatted(strategy.strategyId(), result.reason()));
            }
        }

        if (funded.isEmpty()) {
            String why = String.join("; ", rejected.subList(0, Math.min(3, rejected.size())));
            return allCash(reading, totalCapital, budget,
                    "Aucune strategie ne merite de capital en regime « %s ». %s"
                            .formatted(reading.regime().labelFr(), why));
        }

        double totalScore = funded.values().stream().mapToDouble(Score::value).sum();
        Map<String, Double> raw = new LinkedHashMap<>();
        funded.forEach((strategy, result) ->
                raw.put(strategy.strategyId(), result.value() / totalScore * budget));

        Map<String, Double> capped = applyCaps(raw, funded.keySet().stream()
                .collect(HashMap::new,
                        (map, s) -> map.put(s.strategyId(), s),
                        HashMap::putAll), policy);

        List<AllocationSlice> slices = new ArrayList<>();
        funded.forEach((strategy, result) -> {
            double fraction = capped.getOrDefault(strategy.strategyId(), 0.0);
            if (fraction >= policy.minimumMeaningfulSlice()) {
                slices.add(new AllocationSlice(strategy.strategyId(), strategy.symbol(),
                        Numbers.round(fraction, 6), 0.0, result.reason()));
            }
        });

        double invested = slices.stream().mapToDouble(AllocationSlice::fraction).sum();
        return new Allocation(reading, slices, Numbers.round(1.0 - invested, 6),
                totalCapital, budget, null,
                rationale(reading, budget, slices.size(), rejected.size()));
    }

    /**
     * Fait respecter les plafonds par strategie puis par symbole.
     *
     * <p>Le capital retire par un plafond part en reserve et n'est pas
     * redistribue : le redistribuer concentrerait davantage ce que le
     * plafond cherchait a disperser.
     */
    private Map<String, Double> applyCaps(Map<String, Double> raw,
                                          Map<String, StrategyView> owners,
                                          RiskPolicy policy) {
        Map<String, Double> capped = new LinkedHashMap<>();
        raw.forEach((id, fraction) ->
                capped.put(id, Math.min(fraction, policy.maxPerStrategy())));

        Map<String, List<String>> bySymbol = new LinkedHashMap<>();
        capped.keySet().forEach(id ->
                bySymbol.computeIfAbsent(owners.get(id).symbol(), k -> new ArrayList<>())
                        .add(id));

        bySymbol.forEach((symbol, ids) -> {
            double total = ids.stream().mapToDouble(capped::get).sum();
            if (total > policy.maxPerSymbol() && total > 0) {
                double scale = policy.maxPerSymbol() / total;
                ids.forEach(id -> capped.put(id, Numbers.round(capped.get(id) * scale, 6)));
            }
        });

        return capped;
    }

    private Allocation allCash(RegimeReading reading, double capital,
                               double budget, String rationale) {
        return new Allocation(reading, List.of(), 1.0, capital, budget, null, rationale);
    }

    private String rationale(RegimeReading reading, double budget,
                             int funded, int rejected) {
        StringBuilder text = new StringBuilder(
                "Regime « %s » lu avec %.0f%% de confiance : budget d'exposition plafonne a %.0f%%."
                        .formatted(reading.regime().labelFr(),
                                reading.confidence() * 100, budget * 100));
        if (funded > 0) {
            text.append(" %d strategie(s) financee(s).".formatted(funded));
        }
        if (rejected > 0) {
            text.append(" %d ecartee(s) faute de merite dans ce regime.".formatted(rejected));
        }
        if (reading.regime() == MarketRegime.CRISIS) {
            text.append(" En crise, l'exposition est reduite independamment "
                    + "des performances affichees.");
        }
        return text.toString();
    }
}
