package com.neurocraft.lockstep.client;

import net.fabricmc.api.ClientModInitializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class TurntableClientMod implements ClientModInitializer {
    public static final Logger LOGGER = LoggerFactory.getLogger("NeuroCraft-Turntable");

    @Override
    public void onInitializeClient() {
        String jobPath = System.getProperty("neurocraft.turntable.job");
        if (jobPath == null || jobPath.isBlank()) {
            jobPath = System.getenv("NEUROCRAFT_TURNTABLE_JOB");
        }
        if (jobPath != null && !jobPath.isBlank()) {
            LOGGER.info("[NeuroCraft Turntable] Configured job file: {}", jobPath);
            TurntableRecorder.init(jobPath.trim());
        }
    }
}
