package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Lecture du regime a un instant donne, avec ses mesures brutes.
 *
 * <p>{@code exposureMultiplier} (0..1) est la reduction decidee hors du
 * marche (contexte macro, derive detectee), appliquee telle quelle au
 * budget. Absente du JSON (ancien emetteur), elle vaut 1.0 : rien.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record RegimeReading(
        MarketRegime regime,
        double confidence,
        @JsonProperty("realized_vol") double realizedVol,
        @JsonProperty("vol_percentile") double volPercentile,
        @JsonProperty("trend_strength") double trendStrength,
        @JsonProperty("mean_correlation") double meanCorrelation,
        @JsonProperty("observed_at") double observedAt,
        String notes,
        @JsonProperty("exposure_multiplier") Double exposureMultiplier) {

    public RegimeReading {
        notes = notes == null ? "" : notes;
        exposureMultiplier = exposureMultiplier == null ? 1.0 : exposureMultiplier;
    }

    /** Sans reduction exterieure. */
    public RegimeReading(MarketRegime regime, double confidence, double realizedVol,
                         double volPercentile, double trendStrength,
                         double meanCorrelation, double observedAt, String notes) {
        this(regime, confidence, realizedVol, volPercentile, trendStrength,
                meanCorrelation, observedAt, notes, 1.0);
    }
}
