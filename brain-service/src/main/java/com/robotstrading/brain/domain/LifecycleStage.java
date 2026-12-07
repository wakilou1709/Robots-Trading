package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonValue;

/**
 * L'echelle de promotion, identique a darwin/contracts.py.
 *
 * <p>Une strategie monte en gagnant sa place et redescend en la perdant.
 * Seul {@link #LIVE} recoit du capital reel.
 */
public enum LifecycleStage {

    RETIRED("retired", 0),
    CANDIDATE("candidate", 1),
    PAPER("paper", 2),
    LIVE("live", 3);

    private final String wireName;
    private final int rank;

    LifecycleStage(String wireName, int rank) {
        this.wireName = wireName;
        this.rank = rank;
    }

    @JsonValue
    public String wireName() {
        return wireName;
    }

    public int rank() {
        return rank;
    }

    @JsonCreator
    public static LifecycleStage fromWire(String value) {
        for (LifecycleStage stage : values()) {
            if (stage.wireName.equals(value)) {
                return stage;
            }
        }
        throw new IllegalArgumentException("stade inconnu : " + value);
    }
}
