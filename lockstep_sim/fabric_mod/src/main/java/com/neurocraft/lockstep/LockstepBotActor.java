package com.neurocraft.lockstep;

import com.mojang.authlib.GameProfile;
import io.netty.channel.embedded.EmbeddedChannel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.network.Connection;
import net.minecraft.network.ConnectionProtocol;
import net.minecraft.network.PacketSendListener;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ClientInformation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.network.CommonListenerCookie;
import net.minecraft.server.network.ServerGamePacketListenerImpl;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.projectile.AbstractArrow;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.ShieldItem;
import net.minecraft.world.item.context.UseOnContext;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import org.jetbrains.annotations.Nullable;

import java.util.EnumMap;
import java.util.List;
import java.util.UUID;

/**
 * Real server-side Mojang 1.20.4 ServerPlayer actor driven directly in lockstep
 * without any TCP client or Mineflayer packet overhead.
 */
public class LockstepBotActor extends ServerPlayer {
    public float chunkDamageDealt = 0.0f;
    public float chunkDamageTaken = 0.0f;
    public int chunkBlocksPlaced = 0;
    public int chunkAttacks = 0;
    public int chunkKills = 0;
    public boolean diedThisEpisode = false;

    private double baseMfYawRad = 0.0;
    private double baseMfPitchRad = 0.0;
    private int bowChargeTicks = 0;
    private int placeCooldown = 0;
    private final EnumMap<EquipmentSlot, ItemStack> lastSyncedEquipment = new EnumMap<>(EquipmentSlot.class);

    private static class DummyConnection extends Connection {
        DummyConnection() {
            super(PacketFlow.SERVERBOUND);
        }

        @Override
        public void send(Packet<?> packet) {
            // No-op: pure in-memory lockstep actor
        }

        @Override
        public void send(Packet<?> packet, @Nullable PacketSendListener listener) {
            // No-op
        }

        @Override
        public void send(Packet<?> packet, @Nullable PacketSendListener listener, boolean flush) {
            // No-op
        }

        @Override
        public boolean isConnected() {
            return true;
        }
    }

    public LockstepBotActor(MinecraftServer server, ServerLevel level, String username) {
        super(server, level, new GameProfile(UUID.nameUUIDFromBytes(("LockstepBot:" + username).getBytes()), username), ClientInformation.createDefault());
        DummyConnection conn = new DummyConnection();
        EmbeddedChannel ch = new EmbeddedChannel(conn);
        ch.attr(Connection.ATTRIBUTE_SERVERBOUND_PROTOCOL).set(ConnectionProtocol.PLAY.codec(PacketFlow.SERVERBOUND));
        ch.attr(Connection.ATTRIBUTE_CLIENTBOUND_PROTOCOL).set(ConnectionProtocol.PLAY.codec(PacketFlow.CLIENTBOUND));
        this.connection = new ServerGamePacketListenerImpl(
            server,
            conn,
            this,
            new CommonListenerCookie(this.getGameProfile(), 0, ClientInformation.createDefault())
        );
        this.setInvulnerable(false);
    }

    public void resetForArena(double x, double y, double z, float vanillaYRot, float vanillaXRot) {
        this.setHealth(this.getMaxHealth());
        this.getFoodData().setFoodLevel(20);
        this.getFoodData().setSaturation(5.0f);
        this.setDeltaMovement(Vec3.ZERO);
        this.fallDistance = 0.0f;
        this.clearFire();
        this.removeAllEffects();
        this.stopUsingItem();
        this.setShiftKeyDown(false);
        this.setSprinting(false);
        this.getInventory().clearContent();
        this.setPos(x, y, z);
        this.setYRot(vanillaYRot);
        this.setXRot(vanillaXRot);
        this.setYHeadRot(vanillaYRot);
        this.yBodyRot = vanillaYRot;
        this.resetChunkCounters();
        this.diedThisEpisode = false;
        this.bowChargeTicks = 0;
        this.placeCooldown = 0;
        this.invulnerableTime = 0;
        this.attackStrengthTicker = 20;
        this.syncEquipmentAttributes();
    }

    /**
     * Mirrors LivingEntity.detectEquipmentUpdates() so MAINHAND sword damage, attack speed,
     * and CHEST/OFFHAND armor attributes apply in lockstep without ServerGamePacketListenerImpl.tick().
     */
    public void syncEquipmentAttributes() {
        for (EquipmentSlot slot : EquipmentSlot.values()) {
            ItemStack current = this.getItemBySlot(slot);
            ItemStack prev = this.lastSyncedEquipment.getOrDefault(slot, ItemStack.EMPTY);
            if (!ItemStack.matches(prev, current)) {
                if (!prev.isEmpty()) {
                    this.getAttributes().removeAttributeModifiers(prev.getAttributeModifiers(slot));
                }
                if (!current.isEmpty()) {
                    this.getAttributes().addTransientAttributeModifiers(current.getAttributeModifiers(slot));
                }
                this.lastSyncedEquipment.put(slot, current.copy());
            }
        }
    }

    public void resetChunkCounters() {
        this.chunkDamageDealt = 0.0f;
        this.chunkDamageTaken = 0.0f;
        this.chunkBlocksPlaced = 0;
        this.chunkAttacks = 0;
        this.chunkKills = 0;
    }

    public void captureTick0AimFrame() {
        this.baseMfYawRad = StateEncoder.vanillaYRotToMineflayerYaw(this.getYRot());
        this.baseMfPitchRad = StateEncoder.vanillaXRotToMineflayerPitch(this.getXRot());
    }

    @Override
    public boolean hurt(DamageSource source, float amount) {
        if (this.diedThisEpisode) return false;
        float before = this.getHealth();
        if (amount > 0.0f && before - amount <= 0.0f) {
            // Prevent ServerPlayer.die() from setting dead=true / removalReason=KILLED across arena resets
            this.chunkDamageTaken += before;
            this.diedThisEpisode = true;
            this.setHealth(1.0f);
            return true;
        }
        boolean ok = super.hurt(source, amount);
        float after = this.getHealth();
        if (ok && after < before) {
            this.chunkDamageTaken += (before - after);
        }
        return ok;
    }

    /**
     * Applies 1 tick of the 8-tick ActionHead motor chunk using exact Mojang 1.20.4 physics.
     */
    public void applyMotorStepAndTick(
        double deltaYawDeg,
        double deltaPitchDeg,
        double vx,
        double vz,
        boolean jump,
        boolean sprint,
        boolean sneak,
        boolean attack,
        boolean useItem,
        boolean swapSlot
    ) {
        if (this.diedThisEpisode) return;
        this.syncEquipmentAttributes();
        if (this.placeCooldown > 0) this.placeCooldown--;

        // 1. Apply aim relative to tick-0 camera frame (matching vlaClient.ts executeMotorActionChunk)
        double clampedDyaw = Math.max(-180.0, Math.min(180.0, Double.isFinite(deltaYawDeg) ? deltaYawDeg : 0.0));
        double clampedDpitch = Math.max(-90.0, Math.min(90.0, Double.isFinite(deltaPitchDeg) ? deltaPitchDeg : 0.0));
        double targetMfYaw = this.baseMfYawRad + Math.toRadians(clampedDyaw);
        double targetMfPitch = Math.max(-Math.PI / 2.0, Math.min(Math.PI / 2.0, this.baseMfPitchRad + Math.toRadians(clampedDpitch)));
        float newYRot = StateEncoder.mineflayerYawToVanillaYRot(targetMfYaw);
        float newXRot = StateEncoder.mineflayerPitchToVanillaXRot(targetMfPitch);
        this.setYRot(newYRot);
        this.setXRot(newXRot);
        this.setYHeadRot(newYRot);
        this.yBodyRot = newYRot;

        // 2. Movement controls (Vanilla LivingEntity.travel uses xxa > 0 = left, zza > 0 = forward)
        float forward = vz > 0.1 ? 1.0f : (vz < -0.1 ? -1.0f : 0.0f);
        float strafe = vx < -0.1 ? 1.0f : (vx > 0.1 ? -1.0f : 0.0f);
        if (sneak) {
            forward *= 0.3f;
            strafe *= 0.3f;
        }
        this.setShiftKeyDown(sneak);
        this.setSprinting(sprint && forward > 0.0f && !sneak && !this.isUsingItem());
        this.xxa = strafe;
        this.zza = forward;

        if (jump && (this.onGround() || this.isInWater())) {
            this.jumpFromGround();
        }

        // Literal Mojang 1.20.4 movement, gravity, friction, sprint-jump, sneak edge-clamp & AABB collision
        this.travel(new Vec3(this.xxa, 0.0, this.zza));
        this.attackStrengthTicker++;

        // 3. Hotbar swap
        if (swapSlot) {
            this.getInventory().selected = (this.getInventory().selected + 1) % 9;
        }

        // 4. Melee attack (literal Mojang 1.9+ attack cooldown, knockback & damage)
        if (attack && this.getAttackStrengthScale(0.5f) >= 0.7f) {
            LivingEntity target = findMeleeTarget(3.4);
            if (target != null) {
                float beforeHp = target.getHealth();
                this.attack(target);
                this.swing(InteractionHand.MAIN_HAND);
                this.chunkAttacks++;
                float afterHp = target.isAlive() ? target.getHealth() : 0.0f;
                if (afterHp < beforeHp) {
                    this.chunkDamageDealt += (beforeHp - afterHp);
                }
                if (!target.isAlive() || target.isDeadOrDying()) {
                    this.chunkKills++;
                }
            }
        }

        // 5. Use item: shield / bow / block placement
        ItemStack main = this.getMainHandItem();
        ItemStack off = this.getOffhandItem();
        if (useItem) {
            if (main.getItem() instanceof BowItem) {
                if (!this.isUsingItem()) {
                    this.startUsingItem(InteractionHand.MAIN_HAND);
                }
                this.bowChargeTicks++;
            } else if (off.getItem() instanceof ShieldItem) {
                if (!this.isUsingItem()) {
                    this.startUsingItem(InteractionHand.OFF_HAND);
                }
            } else if (main.getItem() instanceof BlockItem blockItem && this.placeCooldown == 0) {
                tryPlaceBlock(blockItem, main);
            }
        } else {
            if (this.bowChargeTicks >= 6 && main.getItem() instanceof BowItem) {
                int timeLeft = main.getUseDuration() - Math.min(20, this.bowChargeTicks);
                main.releaseUsing(this.level(), this, timeLeft);
                this.stopUsingItem();
                this.bowChargeTicks = 0;
            } else if (this.isUsingItem()) {
                this.stopUsingItem();
                this.bowChargeTicks = 0;
            }
        }

        // Tick invulnerability frames, fire, item-use updates
        if (this.invulnerableTime > 0) this.invulnerableTime--;
        if (this.isUsingItem()) {
            this.updateUsingItem(this.getUseItem());
        }
    }

    @Nullable
    private LivingEntity findMeleeTarget(double reach) {
        Vec3 eye = this.getEyePosition();
        Vec3 look = this.getLookAngle();
        AABB box = this.getBoundingBox().inflate(reach);
        List<LivingEntity> candidates = this.level().getEntitiesOfClass(
            LivingEntity.class,
            box,
            e -> e != this && e.isAlive() && !(e instanceof LockstepBotActor)
        );
        LivingEntity best = null;
        double bestScore = -1.0;
        for (LivingEntity e : candidates) {
            Vec3 toTarget = e.getBoundingBox().getCenter().subtract(eye);
            double dist = toTarget.length();
            if (dist > reach || dist < 1e-4) continue;
            double dot = look.dot(toTarget.normalize());
            if (dot > 0.65 && dot > bestScore) {
                bestScore = dot;
                best = e;
            }
        }
        return best;
    }

    private void tryPlaceBlock(BlockItem blockItem, ItemStack stack) {
        Vec3 eye = this.getEyePosition();
        Vec3 end = eye.add(this.getLookAngle().scale(4.5));
        BlockHitResult hit = this.level().clip(new ClipContext(eye, end, ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, this));
        if (hit.getType() == HitResult.Type.BLOCK) {
            BlockPos placePos = hit.getBlockPos().relative(hit.getDirection());
            if (this.level().getBlockState(placePos).isAir() && !this.getBoundingBox().intersects(new AABB(placePos))) {
                UseOnContext ctx = new UseOnContext(this, InteractionHand.MAIN_HAND, hit);
                if (blockItem.useOn(ctx).consumesAction()) {
                    this.chunkBlocksPlaced++;
                    this.placeCooldown = 3;
                }
            }
        }
    }
}
