package com.robotstrading.brain.domain;

import java.math.BigDecimal;
import java.math.RoundingMode;

/**
 * Arrondi compatible avec Python.
 *
 * <p>{@code round()} en Python arrondit la moitie vers le pair (arrondi
 * dit « du banquier »), la ou {@code Math.round} en Java arrondit la
 * moitie vers le haut : {@code round(0.5)} vaut 0 en Python et 1 en
 * Java. Les deux cerveaux divergeraient alors sur la sixieme decimale
 * des allocations, et le test de conformite echouerait sans que la cause
 * saute aux yeux.
 */
public final class Numbers {

    private Numbers() {
    }

    /** Arrondit comme {@code round(value, places)} en Python. */
    public static double round(double value, int places) {
        if (!Double.isFinite(value)) {
            return value;
        }
        return BigDecimal.valueOf(value)
                .setScale(places, RoundingMode.HALF_EVEN)
                .doubleValue();
    }
}
