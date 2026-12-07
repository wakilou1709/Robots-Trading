package com.robotstrading.brain.web;

import com.robotstrading.brain.service.OrganismState;
import java.io.IOException;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArraySet;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.TextWebSocketHandler;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.json.JsonMapper;

/**
 * Diffuse l'etat de l'organisme en direct.
 *
 * <p>Un client qui se connecte recoit immediatement l'etat courant, puis
 * chaque mise a jour. Sans cet envoi initial, un tableau de bord ouvert
 * entre deux cycles resterait vide sans qu'on sache si le service est
 * tombe ou simplement silencieux.
 */
@Component
public class LiveUpdateHandler extends TextWebSocketHandler {

    private static final Logger log = LoggerFactory.getLogger(LiveUpdateHandler.class);
    private static final ObjectMapper MAPPER = JsonMapper.builder().build();

    private final Set<WebSocketSession> sessions = new CopyOnWriteArraySet<>();
    private final OrganismState state;

    public LiveUpdateHandler(OrganismState state) {
        this.state = state;
        state.onChange(this::broadcast);
    }

    @Override
    public void afterConnectionEstablished(WebSocketSession session) {
        sessions.add(session);
        log.info("tableau de bord connecte ({} au total)", sessions.size());
        send(session, state.snapshot());
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) {
        sessions.remove(session);
    }

    private void broadcast(OrganismState.Snapshot snapshot) {
        sessions.forEach(session -> send(session, snapshot));
    }

    private void send(WebSocketSession session, OrganismState.Snapshot snapshot) {
        if (!session.isOpen()) {
            sessions.remove(session);
            return;
        }
        try {
            session.sendMessage(new TextMessage(MAPPER.writeValueAsString(snapshot)));
        } catch (IOException | RuntimeException exc) {
            log.warn("envoi impossible, session retiree : {}", exc.getMessage());
            sessions.remove(session);
        }
    }
}
