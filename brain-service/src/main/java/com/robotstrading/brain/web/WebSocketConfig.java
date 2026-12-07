package com.robotstrading.brain.web;

import org.springframework.context.annotation.Configuration;
import org.springframework.web.socket.config.annotation.EnableWebSocket;
import org.springframework.web.socket.config.annotation.WebSocketConfigurer;
import org.springframework.web.socket.config.annotation.WebSocketHandlerRegistry;

/** Expose la diffusion temps reel sur /ws/live. */
@Configuration
@EnableWebSocket
public class WebSocketConfig implements WebSocketConfigurer {

    private final LiveUpdateHandler handler;

    public WebSocketConfig(LiveUpdateHandler handler) {
        this.handler = handler;
    }

    @Override
    public void registerWebSocketHandlers(WebSocketHandlerRegistry registry) {
        // Le tableau de bord tourne sur un autre port en developpement.
        registry.addHandler(handler, "/ws/live").setAllowedOriginPatterns("*");
    }
}
