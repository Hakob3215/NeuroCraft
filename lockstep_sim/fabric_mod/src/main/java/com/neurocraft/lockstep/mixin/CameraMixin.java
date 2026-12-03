package com.neurocraft.lockstep.mixin;

import com.neurocraft.lockstep.client.TurntableRecorder;
import net.minecraft.client.Camera;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.BlockGetter;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Camera.class)
public abstract class CameraMixin {
    @Shadow protected abstract void setPosition(double x, double y, double z);
    @Shadow protected abstract void setRotation(float yRot, float xRot);

    @Inject(method = "setup", at = @At("TAIL"))
    private void neurocraft$overrideCamera(
        BlockGetter level, Entity entity, boolean detached, boolean thirdPersonReverse, float partialTick, CallbackInfo ci
    ) {
        if (!TurntableRecorder.hasCameraOverride()) return;
        this.setPosition(TurntableRecorder.camX, TurntableRecorder.camY, TurntableRecorder.camZ);
        this.setRotation(TurntableRecorder.camYaw, TurntableRecorder.camPitch);
    }
}
