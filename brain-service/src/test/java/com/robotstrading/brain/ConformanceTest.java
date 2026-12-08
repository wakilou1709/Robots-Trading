package com.robotstrading.brain;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.json.JsonMapper;
import com.robotstrading.brain.domain.Allocation;
import com.robotstrading.brain.domain.AllocationSlice;
import com.robotstrading.brain.domain.Evaluation;
import com.robotstrading.brain.domain.LifecycleStage;
import com.robotstrading.brain.domain.MarketRegime;
import com.robotstrading.brain.domain.RegimeReading;
import com.robotstrading.brain.domain.RiskPolicy;
import com.robotstrading.brain.domain.StrategyView;
import com.robotstrading.brain.service.AllocationService;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Rejoue en Java les cas de reference produits par le cerveau Python.
 *
 * <p>La logique d'allocation existe deux fois : en Python pour la
 * simulation, en Java pour la production. Deux implementations d'une
 * meme regle derivent toujours -- l'une est corrigee, l'autre non, et
 * plus personne ne sait laquelle decide. Ces cas sont le contrat qui
 * l'interdit : si une regle change d'un seul cote, ce test casse.
 *
 * <p>Regenerer apres toute modification deliberee :
 * {@code python3 -m darwin.conformance --write}
 */
class ConformanceTest {

    private static final Path CASES =
            Path.of("..", "darwin", "conformance_cases.json");

    private static final ObjectMapper MAPPER = JsonMapper.builder().build();

    private final AllocationService brain = new AllocationService();

    // -- chargement --------------------------------------------------------

    private static JsonNode fixtures() throws IOException {
        assertThat(CASES)
                .withFailMessage("cas de conformite absents : %s — lancer "
                        + "`python3 -m darwin.conformance --write`", CASES.toAbsolutePath())
                .exists();
        return MAPPER.readTree(Files.readString(CASES));
    }

    static Stream<org.junit.jupiter.params.provider.Arguments> cases() throws IOException {
        List<org.junit.jupiter.params.provider.Arguments> rows = new ArrayList<>();
        for (JsonNode node : fixtures().get("cases")) {
            rows.add(org.junit.jupiter.params.provider.Arguments.of(
                    node.get("name").asText(), node));
        }
        return rows.stream();
    }

    private static double tolerance() throws IOException {
        return fixtures().path("tolerance").asDouble(1e-9);
    }

    // -- traduction JSON -> domaine ---------------------------------------

    private static RiskPolicy policy(JsonNode node) {
        return new RiskPolicy(
                node.get("max_per_strategy").asDouble(),
                node.get("max_per_symbol").asDouble(),
                node.get("unknown_regime_discount").asDouble(),
                node.get("minimum_meaningful_slice").asDouble(),
                node.get("confidence_floor").asDouble());
    }

    private static RegimeReading reading(JsonNode node) {
        return new RegimeReading(
                MarketRegime.fromWire(node.get("regime").asText()),
                node.get("confidence").asDouble(),
                node.get("realized_vol").asDouble(),
                node.get("vol_percentile").asDouble(),
                node.get("trend_strength").asDouble(),
                node.get("mean_correlation").asDouble(),
                node.path("observed_at").asDouble(0),
                node.path("notes").asText(""),
                node.path("exposure_multiplier").asDouble(1.0));
    }

    private static Evaluation evaluation(JsonNode node) {
        if (node == null || node.isNull()) {
            return null;
        }
        Map<String, Double> byRegime = new HashMap<>();
        for (Map.Entry<String, JsonNode> entry : node.path("return_by_regime").properties()) {
            byRegime.put(entry.getKey(), entry.getValue().asDouble());
        }
        Map<String, Integer> tradesByRegime = new HashMap<>();
        for (Map.Entry<String, JsonNode> entry : node.path("trades_by_regime").properties()) {
            tradesByRegime.put(entry.getKey(), entry.getValue().asInt());
        }
        return new Evaluation(
                node.path("genome_id").asText(""),
                node.path("world_id").asText(""),
                node.path("total_return").asDouble(0),
                node.path("cagr").asDouble(0),
                node.path("sharpe").asDouble(0),
                node.path("sortino").asDouble(0),
                node.path("max_drawdown").asDouble(0),
                node.path("profit_factor").asDouble(0),
                node.path("win_rate").asDouble(0),
                node.path("trade_count").asInt(0),
                node.path("exposure").asDouble(0),
                node.path("total_costs").asDouble(0),
                byRegime, tradesByRegime,
                node.path("error").asText(""));
    }

    private static List<StrategyView> strategies(JsonNode node) {
        List<StrategyView> views = new ArrayList<>();
        for (JsonNode row : node) {
            views.add(new StrategyView(
                    row.get("strategy_id").asText(),
                    row.get("genome_id").asText(),
                    row.get("symbol").asText(),
                    LifecycleStage.fromWire(row.get("stage").asText()),
                    evaluation(row.get("latest"))));
        }
        return views;
    }

    // -- le test ------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    @DisplayName("Le cerveau Java decide comme le cerveau Python")
    void javaMatchesPython(String name, JsonNode node) throws IOException {
        double tolerance = tolerance();
        RiskPolicy policy = policy(node.get("policy"));
        RegimeReading reading = reading(node.get("reading"));
        List<StrategyView> population = strategies(node.get("strategies"));
        double capital = node.get("total_capital").asDouble();
        JsonNode expected = node.get("expected");
        String why = node.path("description").asText();

        Allocation actual = brain.allocate(population, reading, policy, capital);

        assertThat(actual.exposureBudget())
                .withFailMessage("[%s] budget d'exposition : attendu %s, obtenu %s — %s",
                        name, expected.get("exposure_budget").asDouble(),
                        actual.exposureBudget(), why)
                .isCloseTo(expected.get("exposure_budget").asDouble(), within(tolerance));

        assertThat(actual.cashFraction())
                .withFailMessage("[%s] part en reserve : attendu %s, obtenu %s — %s",
                        name, expected.get("cash_fraction").asDouble(),
                        actual.cashFraction(), why)
                .isCloseTo(expected.get("cash_fraction").asDouble(), within(tolerance));

        JsonNode expectedSlices = expected.get("slices");
        assertThat(actual.slices())
                .withFailMessage("[%s] nombre de lignes : attendu %d, obtenu %d — %s",
                        name, expectedSlices.size(), actual.slices().size(), why)
                .hasSize(expectedSlices.size());

        for (int i = 0; i < expectedSlices.size(); i++) {
            JsonNode wanted = expectedSlices.get(i);
            AllocationSlice got = actual.slices().get(i);
            assertThat(got.strategyId())
                    .withFailMessage("[%s] ligne %d : strategie attendue %s, obtenue %s",
                            name, i, wanted.get("strategy_id").asText(), got.strategyId())
                    .isEqualTo(wanted.get("strategy_id").asText());
            assertThat(got.symbol()).isEqualTo(wanted.get("symbol").asText());
            assertThat(got.fraction())
                    .withFailMessage("[%s] ligne %d (%s) : part attendue %s, obtenue %s — %s",
                            name, i, got.strategyId(), wanted.get("fraction").asDouble(),
                            got.fraction(), why)
                    .isCloseTo(wanted.get("fraction").asDouble(), within(tolerance));
        }

        assertThat(actual.check())
                .withFailMessage("[%s] le plan ne s'equilibre pas : %s", name, actual.check())
                .isEmpty();
    }

    @Test
    @DisplayName("Les cas couvrent tous les regimes de marche")
    void everyRegimeIsExercised() throws IOException {
        List<String> seen = new ArrayList<>();
        for (JsonNode node : fixtures().get("cases")) {
            seen.add(node.get("reading").get("regime").asText());
        }
        assertThat(seen)
                .withFailMessage("des regimes ne sont jamais testes : %s", seen)
                .contains(MarketRegime.CALM_TREND.wireName(),
                        MarketRegime.CRISIS.wireName(),
                        MarketRegime.VOLATILE_TREND.wireName(),
                        MarketRegime.VOLATILE_RANGE.wireName());
    }

    @Test
    @DisplayName("L'arrondi suit Python, pas Java")
    void roundingMatchesPython() {
        // Python : round(0.5) == 0, round(1.5) == 2, round(2.5) == 2.
        // Java   : Math.round(0.5) == 1. Sans arrondi du banquier, les
        // deux cerveaux divergeraient sur la sixieme decimale.
        assertThat(com.robotstrading.brain.domain.Numbers.round(0.5, 0)).isEqualTo(0.0);
        assertThat(com.robotstrading.brain.domain.Numbers.round(1.5, 0)).isEqualTo(2.0);
        assertThat(com.robotstrading.brain.domain.Numbers.round(2.5, 0)).isEqualTo(2.0);
        assertThat(com.robotstrading.brain.domain.Numbers.round(0.1234565, 6))
                .isEqualTo(0.123456);
    }
}
