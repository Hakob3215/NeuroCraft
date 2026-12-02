package com.neurocraft.lockstep;

import net.fabricmc.api.DedicatedServerModInitializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class LockstepMod implements DedicatedServerModInitializer {
    public static final String MOD_ID = "neurocraft_lockstep";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

    @Override
    public void onInitializeServer() {
        boolean enabled = Boolean.parseBoolean(System.getProperty("neurocraft.lockstep", "false"));
        int port = Integer.getInteger("neurocraft.port", 25600);
        LOGGER.info("[NeuroCraft Lockstep] Mod initialized (enabled={}, port={})", enabled, port);
        LockstepBridge.configure(enabled, port);
    }
}
