package com.robotstrading.brain.domain;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;

/** Le plan de capital complet a un instant, et sa justification. */
public record Allocation(
        RegimeReading regime,
        List<AllocationSlice> slices,
        @JsonProperty("cash_fraction") double cashFraction,
        @JsonProperty("total_capital") double totalCapital,
        @JsonProperty("exposure_budget") double exposureBudget,
        @JsonProperty("decided_at") Instant decidedAt,
        String rationale) {

    public Allocation {
        slices = slices == null ? List.of() : List.copyOf(slices);
        decidedAt = decidedAt == null ? Instant.now() : decidedAt;
        rationale = rationale == null ? "" : rationale;
    }

    @JsonProperty("invested_fraction")
    public double investedFraction() {
        return slices.stream().mapToDouble(AllocationSlice::fraction).sum();
    }

    /** Invariants du plan. Une liste vide signifie un plan sain. */
    public List<String> check() {
        List<String> problems = new ArrayList<>();
        double total = investedFraction() + cashFraction;
        if (Math.abs(total - 1.0) > 1e-6) {
            problems.add("les parts totalisent %.6f au lieu de 1.0".formatted(total));
        }
        for (AllocationSlice slice : slices) {
            if (slice.fraction() < 0) {
                problems.add("%s a une part negative (%s)"
                        .formatted(slice.strategyId(), slice.fraction()));
            }
        }
        if (cashFraction < 0) {
            problems.add("le cash est negatif (%s)".formatted(cashFraction));
        }
        return problems;
    }
}
