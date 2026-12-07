package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Les limites que l'allocation ne franchit jamais.
 * Valeurs par defaut identiques a darwin/brain.py.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record RiskPolicy(
        @JsonProperty("max_per_strategy") double maxPerStrategy,
        @JsonProperty("max_per_symbol") double maxPerSymbol,
        @JsonProperty("unknown_regime_discount") double unknownRegimeDiscount,
        @JsonProperty("minimum_meaningful_slice") double minimumMeaningfulSlice,
        @JsonProperty("confidence_floor") double confidenceFloor) {

    public static RiskPolicy defaults() {
        return new RiskPolicy(0.25, 0.40, 0.35, 0.02, 0.5);
    }
}
