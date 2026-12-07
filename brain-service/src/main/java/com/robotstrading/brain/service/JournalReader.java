package com.robotstrading.brain.service;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.json.JsonMapper;

/**
 * Lit le journal append-only ecrit par la boucle Python.
 *
 * <p>Le service ne l'ecrit jamais : une seule couche tient la plume,
 * sinon deux processus s'entrelacent et le fichier devient illisible.
 */
@Service
public class JournalReader {

    private static final Logger log = LoggerFactory.getLogger(JournalReader.class);
    private static final ObjectMapper MAPPER = JsonMapper.builder().build();

    private final Path journalPath;

    public JournalReader(@Value("${darwin.journal-path:../darwin_state/journal.jsonl}")
                         String journalPath) {
        this.journalPath = Path.of(journalPath);
    }

    public Path path() {
        return journalPath.toAbsolutePath();
    }

    public boolean exists() {
        return Files.exists(journalPath);
    }

    /**
     * Les {@code limit} dernieres entrees, les plus recentes en dernier.
     *
     * <p>Une ligne illisible est signalee et sautee plutot que de faire
     * echouer la lecture entiere : un journal tronque par une coupure
     * doit rester exploitable.
     */
    public List<Map<String, Object>> tail(int limit) {
        if (!exists()) {
            return List.of();
        }
        List<Map<String, Object>> entries = new ArrayList<>();
        try (Stream<String> lines = Files.lines(journalPath, StandardCharsets.UTF_8)) {
            lines.forEach(line -> {
                if (line.isBlank()) {
                    return;
                }
                try {
                    JsonNode node = MAPPER.readTree(line);
                    entries.add(MAPPER.convertValue(node, Map.class));
                } catch (RuntimeException exc) {
                    log.warn("ligne de journal illisible, ignoree : {}", exc.getMessage());
                }
            });
        } catch (IOException exc) {
            log.warn("journal illisible ({}) : {}", journalPath, exc.getMessage());
            return List.of();
        }
        if (limit <= 0 || entries.size() <= limit) {
            return Collections.unmodifiableList(entries);
        }
        return List.copyOf(entries.subList(entries.size() - limit, entries.size()));
    }
}
