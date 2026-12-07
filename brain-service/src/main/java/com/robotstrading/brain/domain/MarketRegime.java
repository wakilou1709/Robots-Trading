package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonValue;

/**
 * Les regimes de marche, identiques a darwin/contracts.py.
 *
 * <p>Le cerveau ne demande pas « quelle strategie est la meilleure »
 * mais « laquelle est la meilleure dans ce regime-ci ».
 */
public enum MarketRegime {

    CALM_TREND("calm_trend", "calme et directionnel"),
    CALM_RANGE("calm_range", "calme et sans direction"),
    VOLATILE_TREND("volatile_trend", "volatil mais directionnel"),
    VOLATILE_RANGE("volatile_range", "volatil et hache"),
    CRISIS("crisis", "crise");

    private final String wireName;
    private final String labelFr;

    MarketRegime(String wireName, String labelFr) {
        this.wireName = wireName;
        this.labelFr = labelFr;
    }

    /** Le nom tel qu'il circule en JSON entre Python et Java. */
    @JsonValue
    public String wireName() {
        return wireName;
    }

    public String labelFr() {
        return labelFr;
    }

    @JsonCreator
    public static MarketRegime fromWire(String value) {
        for (MarketRegime regime : values()) {
            if (regime.wireName.equals(value)) {
                return regime;
            }
        }
        throw new IllegalArgumentException("regime inconnu : " + value);
    }
}
