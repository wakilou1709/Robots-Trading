package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonProperty;

/** Ce que le cerveau accorde a une strategie, et pourquoi. */
public record AllocationSlice(
        @JsonProperty("strategy_id") String strategyId,
        String symbol,
        double fraction,
        @JsonProperty("previous_fraction") double previousFraction,
        String reason) {

    public double delta() {
        return fraction - previousFraction;
    }
}
