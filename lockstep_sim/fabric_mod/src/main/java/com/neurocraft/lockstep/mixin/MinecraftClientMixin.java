package com.neurocraft.lockstep.mixin;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.neurocraft.lockstep.client.TurntableRecorder;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(Minecraft.class)
public class MinecraftClientMixin {
    @Inject(method = "getMainRenderTarget", at = @At("HEAD"), cancellable = true)
    private void neurocraft$redirectRenderTarget(CallbackInfoReturnable<RenderTarget> cir) {
        RenderTarget override = TurntableRecorder.getOverrideTarget();
        if (override != null) {
            cir.setReturnValue(override);
        }
    }

    @Inject(method = "tick", at = @At("TAIL"))
    private void neurocraft$onClientTick(CallbackInfo ci) {
        TurntableRecorder.onClientTick((Minecraft) (Object) this);
    }
}
