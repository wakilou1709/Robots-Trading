package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.Map;

/**
 * Le verdict d'un monde sur un genome. Reflete darwin/contracts.py.
 *
 * <p>La fitness est recalculee ici plutot que lue depuis le JSON :
 * c'est ce qui fait du test de conformite une verification de la regle
 * et non une simple recopie de valeurs.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record Evaluation(
        @JsonProperty("genome_id") String genomeId,
        @JsonProperty("world_id") String worldId,
        @JsonProperty("total_return") double totalReturn,
        double cagr,
        double sharpe,
        double sortino,
        @JsonProperty("max_drawdown") double maxDrawdown,
        @JsonProperty("profit_factor") double profitFactor,
        @JsonProperty("win_rate") double winRate,
        @JsonProperty("trade_count") int tradeCount,
        double exposure,
        @JsonProperty("total_costs") double totalCosts,
        @JsonProperty("return_by_regime") Map<String, Double> returnByRegime,
        @JsonProperty("trades_by_regime") Map<String, Integer> tradesByRegime,
        String error) {

    /** En dessous, l'echantillon est trop maigre pour y croire pleinement. */
    public static final int MIN_TRADES_FOR_FULL_CREDIT = 100;

    /** En dessous, on ne conclut rien du tout. */
    public static final int MIN_TRADES_TO_CONCLUDE = 30;

    /** Drawdown au-dela duquel le resultat ne merite plus d'etre discute. */
    public static final double RUINOUS_DRAWDOWN = 0.35;

    /** Trades minimaux dans un regime pour que ce soit une mesure et non une anecdote. */
    public static final int MIN_TRADES_PER_REGIME = 10;

    public Evaluation {
        returnByRegime = returnByRegime == null ? Map.of() : Map.copyOf(returnByRegime);
        tradesByRegime = tradesByRegime == null ? Map.of() : Map.copyOf(tradesByRegime);
        error = error == null ? "" : error;
    }

    private boolean failed() {
        return !error.isEmpty();
    }

    /** 0..1 : a quel point on a le droit de croire ce resultat. */
    public double evidenceFactor() {
        if (tradeCount <= 0) {
            return 0.0;
        }
        return Math.min(1.0, Math.sqrt((double) tradeCount / MIN_TRADES_FOR_FULL_CREDIT));
    }

    /**
     * Score comparable, valable uniquement entre evaluations d'un meme monde.
     *
     * <p>Calmar borne par une tangente hyperbolique, puis degonfle par le
     * manque de preuves : +60 % sur 12 trades doit perdre contre +25 %
     * sur 300.
     */
    public double fitness() {
        if (failed() || tradeCount == 0) {
            return 0.0;
        }
        double drawdown = Math.max(maxDrawdown, 0.01);
        double calmar = cagr / drawdown;
        double bounded = Math.tanh(calmar / 3.0);
        return Numbers.round(bounded * evidenceFactor(), 6);
    }

    public boolean isCredible() {
        return !failed()
                && tradeCount >= MIN_TRADES_TO_CONCLUDE
                && maxDrawdown < RUINOUS_DRAWDOWN;
    }

    /**
     * Rendement dans un regime donne, ou {@code null} si l'historique
     * dans ce regime est trop mince pour etre autre chose qu'une anecdote.
     */
    public Double returnIn(MarketRegime regime) {
        int trades = tradesByRegime.getOrDefault(regime.wireName(), 0);
        if (trades < MIN_TRADES_PER_REGIME) {
            return null;
        }
        return returnByRegime.get(regime.wireName());
    }
}
