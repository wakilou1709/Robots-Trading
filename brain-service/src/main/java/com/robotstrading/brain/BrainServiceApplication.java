package com.robotstrading.brain;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Le systeme nerveux de l'organisme darwin.
 *
 * <p>Detient l'etat vivant (population, regime, allocation courante),
 * decide ou va le capital, et l'expose en REST et WebSocket aux robots
 * MT5 et au tableau de bord.
 */
@SpringBootApplication
public class BrainServiceApplication {

    public static void main(String[] args) {
        SpringApplication.run(BrainServiceApplication.class, args);
    }
}
