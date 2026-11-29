package com.neurocraft.lockstep.mixin;

import com.neurocraft.lockstep.LockstepBridge;
import net.minecraft.Util;
import net.minecraft.server.MinecraftServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.function.BooleanSupplier;

@Mixin(MinecraftServer.class)
public abstract class MinecraftServerMixin {
    @Shadow
    private long nextTickTimeNanos;

    @Inject(
        method = "runServer",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/server/MinecraftServer;buildServerStatus()Lnet/minecraft/network/protocol/status/ServerStatus;",
            shift = At.Shift.AFTER
        )
    )
    private void neurocraft$onServerReady(CallbackInfo ci) {
        if (LockstepBridge.isLockstepEnabled()) {
            LockstepBridge.getInstance().onServerReady((MinecraftServer) (Object) this);
        }
    }

    @Redirect(
        method = "runServer",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/server/MinecraftServer;waitUntilNextTick()V"
        )
    )
    private void neurocraft$redirectWaitUntilNextTick(MinecraftServer server) {
        if (LockstepBridge.isLockstepEnabled()) {
            LockstepBridge.getInstance().onLockstepBarrier(server);
            this.nextTickTimeNanos = Util.getNanos();
            return;
        }
        // Fallback: preserve vanilla behavior when lockstep mode is disabled
        while (Util.getNanos() < this.nextTickTimeNanos) {
            Thread.yield();
        }
    }

    @Inject(method = "tickServer", at = @At("HEAD"))
    private void neurocraft$onTickHead(BooleanSupplier haveTime, CallbackInfo ci) {
        if (LockstepBridge.isLockstepEnabled()) {
            LockstepBridge.getInstance().onPreTick((MinecraftServer) (Object) this);
        }
    }

    @Inject(method = "tickServer", at = @At("TAIL"))
    private void neurocraft$onTickTail(BooleanSupplier haveTime, CallbackInfo ci) {
        if (LockstepBridge.isLockstepEnabled()) {
            LockstepBridge.getInstance().onPostTick((MinecraftServer) (Object) this);
        }
    }
}
