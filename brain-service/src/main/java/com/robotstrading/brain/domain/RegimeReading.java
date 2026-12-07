package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/** Lecture du regime a un instant donne, avec ses mesures brutes. */
@JsonIgnoreProperties(ignoreUnknown = true)
public record RegimeReading(
        MarketRegime regime,
        double confidence,
        @JsonProperty("realized_vol") double realizedVol,
        @JsonProperty("vol_percentile") double volPercentile,
        @JsonProperty("trend_strength") double trendStrength,
        @JsonProperty("mean_correlation") double meanCorrelation,
        @JsonProperty("observed_at") double observedAt,
        String notes) {

    public RegimeReading {
        notes = notes == null ? "" : notes;
    }
}
