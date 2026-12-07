package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Une strategie telle que le cerveau la voit : son stade, et le dernier
 * verdict rendu sur elle. Le cerveau n'a pas besoin du genome pour
 * decider ou va le capital.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record StrategyView(
        @JsonProperty("strategy_id") String strategyId,
        @JsonProperty("genome_id") String genomeId,
        String symbol,
        LifecycleStage stage,
        Evaluation latest) {

    public double fitness() {
        return latest == null ? 0.0 : latest.fitness();
    }

    public boolean receivesRealCapital() {
        return stage == LifecycleStage.LIVE;
    }
}
