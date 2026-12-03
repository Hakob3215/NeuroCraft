package com.neurocraft.lockstep;

import com.mojang.authlib.GameProfile;
import io.netty.channel.embedded.EmbeddedChannel;
import net.minecraft.advancements.CriteriaTriggers;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.NonNullList;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.Connection;
import net.minecraft.network.ConnectionProtocol;
import net.minecraft.network.PacketSendListener;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.resources.ResourceLocation;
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
import net.minecraft.world.entity.ExperienceOrb;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.projectile.AbstractArrow;
import net.minecraft.world.entity.projectile.ProjectileUtil;
import net.minecraft.world.item.ArmorItem;
import net.minecraft.world.item.AxeItem;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.PickaxeItem;
import net.minecraft.world.item.ShieldItem;
import net.minecraft.world.item.SwordItem;
import net.minecraft.world.item.TieredItem;
import net.minecraft.world.item.context.UseOnContext;
import net.minecraft.world.item.crafting.CraftingRecipe;
import net.minecraft.world.item.crafting.Ingredient;
import net.minecraft.world.item.crafting.RecipeHolder;
import net.minecraft.world.item.crafting.RecipeType;
import net.minecraft.world.item.crafting.SmeltingRecipe;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.EntityHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import org.jetbrains.annotations.Nullable;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Locale;
import java.util.UUID;

/**
 * Real server-side Mojang 1.20.4 ServerPlayer actor driven directly in lockstep
 * without any TCP client or Mineflayer packet overhead.
 */
public class LockstepBotActor extends ServerPlayer {
    public float chunkDamageDealt = 0.0f;
    public float chunkDamageTaken = 0.0f;
    public int chunkBlocksPlaced = 0;
    public int chunkBlocksMined = 0;
    public int chunkHardBlocksMined = 0;
    public int chunkAttacks = 0;
    public int chunkKills = 0;
    public boolean diedThisEpisode = false;

    private static final int MINING_GRACE_MAX = 3;
    private int bowChargeTicks = 0;
    private int eatTicks = 0;
    private int placeCooldown = 0;
    private int survivalTickCounter = 0;
    private @Nullable BlockPos miningPos = null;
    private float miningProgress = 0.0f;
    private int miningGraceTicks = 0;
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
        this.eatTicks = 0;
        this.placeCooldown = 0;
        this.survivalTickCounter = 0;
        this.miningPos = null;
        this.miningProgress = 0.0f;
        this.miningGraceTicks = 0;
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
        this.chunkBlocksMined = 0;
        this.chunkHardBlocksMined = 0;
        this.chunkAttacks = 0;
        this.chunkKills = 0;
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
     * Backward-compatible 10-action overload (swaps slot cyclically if swapSlot=true).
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
        int slotCmd = swapSlot ? ((this.getInventory().selected + 1) % 9) : -1;
        applyMotorStepAndTick(deltaYawDeg, deltaPitchDeg, vx, vz, jump, sprint, sneak, attack, useItem, false, false, slotCmd);
    }

    /**
     * Legacy 12-action overload (boolean swapSlot, digBlock, dropItem).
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
        boolean swapSlot,
        boolean digBlock,
        boolean dropItem
    ) {
        int slotCmd = swapSlot ? ((this.getInventory().selected + 1) % 9) : -1;
        applyMotorStepAndTick(deltaYawDeg, deltaPitchDeg, vx, vz, jump, sprint, sneak, attack, useItem, digBlock, dropItem, slotCmd);
    }

    /**
     * Applies 1 tick of v3 closed-loop motor control using exact Mojang 1.20.4 physics.
     * Action tuple: [dyaw_deg, dpitch_deg, move_x, move_z, jump, sprint, sneak, attack, use_item, dig_block, drop_item, hotbar_slot_cmd].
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
        boolean digBlock,
        boolean dropItem,
        int hotbarSlotCmd
    ) {
        if (this.diedThisEpisode) return;
        this.syncEquipmentAttributes();
        if (this.placeCooldown > 0) this.placeCooldown--;

        // 1. Apply 1-tick closed-loop aim relative to CURRENT camera frame (matching vlaClient.ts)
        double curMfYawRad = StateEncoder.vanillaYRotToMineflayerYaw(this.getYRot());
        double curMfPitchRad = StateEncoder.vanillaXRotToMineflayerPitch(this.getXRot());
        double clampedDyaw = Math.max(-180.0, Math.min(180.0, Double.isFinite(deltaYawDeg) ? deltaYawDeg : 0.0));
        double clampedDpitch = Math.max(-90.0, Math.min(90.0, Double.isFinite(deltaPitchDeg) ? deltaPitchDeg : 0.0));
        double targetMfYaw = curMfYawRad + Math.toRadians(clampedDyaw);
        double targetMfPitch = Math.max(-Math.PI / 2.0, Math.min(Math.PI / 2.0, curMfPitchRad + Math.toRadians(clampedDpitch)));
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

        // 3. Direct hotbar selection (-1 = keep, 0..8 = select slot)
        if (hotbarSlotCmd >= 0 && hotbarSlotCmd < 9) {
            this.getInventory().selected = hotbarSlotCmd;
        }

        // 4. Melee attack (authentic vanilla 1.20.4 crosshair raycast + swing-on-click cooldown reset)
        if (attack) {
            LivingEntity target = findMeleeTarget(3.0);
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
            } else {
                // Whiffing air still swings & resets attack cooldown (kills hold-attack triggerbot)
                this.swing(InteractionHand.MAIN_HAND);
                this.resetAttackStrengthTicker();
            }
        }

        // 5. Use item: bow / shield / eating food / block placement
        ItemStack main = this.getMainHandItem();
        ItemStack off = this.getOffhandItem();
        if (useItem) {
            if (main.getItem() instanceof BowItem) {
                if (!this.isUsingItem()) {
                    this.startUsingItem(InteractionHand.MAIN_HAND);
                }
                this.bowChargeTicks++;
                this.eatTicks = 0;
            } else if (main.isEdible() && this.getFoodData().needsFood()) {
                this.eatTicks++;
                if (this.eatTicks >= 24) {
                    main.finishUsingItem(this.level(), this);
                    this.eatTicks = 0;
                }
            } else if (main.getItem() instanceof BlockItem blockItem && this.placeCooldown == 0 && getCrosshairBlockSemanticId() > 0) {
                if (this.isUsingItem()) {
                    this.stopUsingItem();
                }
                tryPlaceBlock(blockItem, main);
                this.eatTicks = 0;
            } else if (off.getItem() instanceof ShieldItem) {
                if (!this.isUsingItem()) {
                    this.startUsingItem(InteractionHand.OFF_HAND);
                }
                this.eatTicks = 0;
            } else if (main.getItem() instanceof BlockItem blockItem && this.placeCooldown == 0) {
                tryPlaceBlock(blockItem, main);
                this.eatTicks = 0;
            }
        } else {
            this.eatTicks = 0;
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

        // 6. Real block mining (dig_block) + drop_item + automatic nearby ItemEntity pickup
        if (digBlock) {
            tryMineTargetedBlock();
        } else if (this.miningPos != null) {
            this.miningGraceTicks++;
            if (this.miningGraceTicks > MINING_GRACE_MAX) {
                this.miningPos = null;
                this.miningProgress = 0.0f;
                this.miningGraceTicks = 0;
            }
        }
        if (dropItem && !this.getMainHandItem().isEmpty()) {
            ItemStack dropped = this.getInventory().removeItem(this.getInventory().selected, 1);
            if (!dropped.isEmpty()) {
                this.drop(dropped, false, true);
            }
        }
        pickupNearbyItems();

        // 7. Natural survival vitals + chunk tracking
        this.survivalTickCounter++;
        if (this.survivalTickCounter % 40 == 0 && this.getFoodData().getFoodLevel() >= 18 && this.getHealth() < this.getMaxHealth()) {
            this.heal(1.0f);
            this.getFoodData().addExhaustion(2.0f);
        }
        if (this.survivalTickCounter % 16 == 0 && this.level() instanceof ServerLevel sl) {
            sl.getChunkSource().move(this);
        }

        // Tick invulnerability frames, item-use updates
        if (this.invulnerableTime > 0) this.invulnerableTime--;
        if (this.isUsingItem()) {
            this.updateUsingItem(this.getUseItem());
        }
    }

    @Nullable
    private LivingEntity findMeleeTarget(double reach) {
        Vec3 eye = this.getEyePosition();
        Vec3 look = this.getLookAngle();
        Vec3 maxEnd = eye.add(look.scale(reach));
        BlockHitResult blockHit = this.level().clip(
            new ClipContext(eye, maxEnd, ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, this)
        );
        double maxDist = (blockHit.getType() == HitResult.Type.BLOCK)
            ? eye.distanceTo(blockHit.getLocation())
            : reach;
        if (maxDist <= 1e-4) return null;
        Vec3 end = eye.add(look.scale(maxDist));
        AABB searchBox = this.getBoundingBox().expandTowards(look.scale(maxDist)).inflate(1.0);
        EntityHitResult hit = ProjectileUtil.getEntityHitResult(
            this,
            eye,
            end,
            searchBox,
            e -> e != this && e.isAlive() && e instanceof LivingEntity && !(e instanceof LockstepBotActor),
            maxDist * maxDist
        );
        return (hit != null && hit.getEntity() instanceof LivingEntity le) ? le : null;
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

    private void tryMineTargetedBlock() {
        Vec3 eye = this.getEyePosition();
        Vec3 end = eye.add(this.getLookAngle().scale(4.5));
        BlockHitResult hit = this.level().clip(new ClipContext(eye, end, ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, this));
        if (hit.getType() != HitResult.Type.BLOCK) {
            if (this.miningPos != null && ++this.miningGraceTicks > MINING_GRACE_MAX) {
                this.miningPos = null;
                this.miningProgress = 0.0f;
                this.miningGraceTicks = 0;
            }
            return;
        }
        BlockPos pos = hit.getBlockPos();
        BlockState state = this.level().getBlockState(pos);
        float destroySpeed = state.getDestroySpeed(this.level(), pos);
        if (state.isAir() || destroySpeed < 0.0f) {
            if (this.miningPos != null && ++this.miningGraceTicks > MINING_GRACE_MAX) {
                this.miningPos = null;
                this.miningProgress = 0.0f;
                this.miningGraceTicks = 0;
            }
            return;
        }
        if (this.miningPos == null) {
            this.miningPos = pos.immutable();
            this.miningProgress = 0.0f;
            this.miningGraceTicks = 0;
        } else if (!this.miningPos.equals(pos)) {
            if (++this.miningGraceTicks <= MINING_GRACE_MAX) {
                return;
            }
            this.miningPos = pos.immutable();
            this.miningProgress = 0.0f;
            this.miningGraceTicks = 0;
        } else {
            this.miningGraceTicks = 0;
        }
        float delta = state.getDestroyProgress(this, this.level(), pos);
        this.miningProgress += delta;
        if (this.miningProgress >= 1.0f) {
            if (this.level().destroyBlock(pos, true, this)) {
                this.chunkBlocksMined++;
                if (destroySpeed > 0.0f) {
                    this.chunkHardBlocksMined++;
                }
            }
            this.miningPos = null;
            this.miningProgress = 0.0f;
            this.miningGraceTicks = 0;
        }
    }

    public float getMiningProgress01() {
        return Math.max(0.0f, Math.min(1.0f, this.miningProgress));
    }

    public boolean isActivelyMining() {
        return this.miningPos != null && this.miningProgress > 0.0f;
    }

    public float getHeldBlockItemType01() {
        ItemStack main = this.getMainHandItem();
        if (main.isEmpty() || !(main.getItem() instanceof BlockItem)) {
            return 0.0f;
        }
        String n = BuiltInRegistries.ITEM.getKey(main.getItem()).getPath().toLowerCase(Locale.ROOT);
        if ("crafting_table".equals(n) || "furnace".equals(n) || "smoker".equals(n) || "blast_furnace".equals(n)) {
            return 1.0f;
        }
        return 0.5f;
    }

    public String getHeldItemName() {
        ItemStack main = this.getMainHandItem();
        if (main.isEmpty()) return "none";
        return BuiltInRegistries.ITEM.getKey(main.getItem()).getPath().toLowerCase(Locale.ROOT);
    }

    public int getCrosshairBlockCanonicalId() {
        Vec3 eye = this.getEyePosition();
        Vec3 end = eye.add(this.getLookAngle().scale(4.5));
        BlockHitResult hit = this.level().clip(new ClipContext(eye, end, ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, this));
        if (hit.getType() != HitResult.Type.BLOCK) {
            return 0;
        }
        BlockState state = this.level().getBlockState(hit.getBlockPos());
        return state.isAir() ? 0 : StateEncoder.mapBlockToCanonicalId(state.getBlock());
    }

    public int getCrosshairBlockSemanticId() {
        return getCrosshairBlockCanonicalId();
    }

    private void pickupNearbyItems() {
        AABB box = this.getBoundingBox().inflate(1.5, 0.75, 1.5);
        List<ItemEntity> items = this.level().getEntitiesOfClass(ItemEntity.class, box, Entity::isAlive);
        for (ItemEntity item : items) {
            item.playerTouch(this);
        }
        // Vanilla XP orb magnetization (<= 8 blocks) & absorption on contact
        AABB xpBox = this.getBoundingBox().inflate(8.0, 4.0, 8.0);
        List<ExperienceOrb> orbs = this.level().getEntitiesOfClass(ExperienceOrb.class, xpBox, Entity::isAlive);
        for (ExperienceOrb orb : orbs) {
            Vec3 toBot = new Vec3(this.getX() - orb.getX(), this.getY() + 0.5 - orb.getY(), this.getZ() - orb.getZ());
            double distSq = toBot.lengthSqr();
            if (distSq <= 2.25) {
                this.takeXpDelay = 0;
                orb.playerTouch(this);
            } else if (distSq < 64.0) {
                double factor = 1.0 - Math.sqrt(distSq) / 8.0;
                orb.setDeltaMovement(orb.getDeltaMovement().add(toBot.normalize().scale(factor * factor * 0.15)));
            }
        }
    }

    private boolean isNearbyBlock(net.minecraft.world.level.block.Block targetBlock, int radius) {
        BlockPos center = this.blockPosition();
        BlockPos.MutableBlockPos mp = new BlockPos.MutableBlockPos();
        for (int dx = -radius; dx <= radius; dx++) {
            for (int dy = -2; dy <= 2; dy++) {
                for (int dz = -radius; dz <= radius; dz++) {
                    mp.set(center.getX() + dx, center.getY() + dy, center.getZ() + dz);
                    if (this.level().getBlockState(mp).is(targetBlock)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /**
     * Discrete combinatorial GUI operations (strictly allowAutoPrereqs = false).
     */
    public String executeGuiTool(String toolName, String targetItemRaw) {
        String target = (targetItemRaw == null ? "" : targetItemRaw).trim().toLowerCase(Locale.ROOT);
        if ("equip_best".equals(toolName)) {
            return equipBestGear();
        }
        if ("equip_armor_or_item".equals(toolName)) {
            if (!target.isEmpty() && !"best".equals(target) && !"armor".equals(target) && !"gear".equals(target)) {
                return equipSpecificItemToHand(target);
            }
            return equipBestGear();
        }
        if ("craft_item".equals(toolName)) {
            return craftExactItem(target);
        }
        if ("smelt_item".equals(toolName)) {
            return smeltExactItem(target);
        }
        return "UNKNOWN_TOOL:" + toolName;
    }

    private String equipSpecificItemToHand(String targetItem) {
        for (int slot = 0; slot < 36; slot++) {
            ItemStack st = this.getInventory().getItem(slot);
            if (st.isEmpty()) continue;
            String itemName = BuiltInRegistries.ITEM.getKey(st.getItem()).getPath().toLowerCase(Locale.ROOT);
            if (itemName.equals(targetItem)) {
                if (st.getItem() instanceof ArmorItem arm) {
                    EquipmentSlot es = arm.getEquipmentSlot();
                    ItemStack prevArmor = this.getItemBySlot(es);
                    ItemStack newArmor = this.getInventory().removeItem(slot, 1);
                    if (!prevArmor.isEmpty()) this.getInventory().add(prevArmor.copy());
                    this.setItemSlot(es, newArmor);
                    syncEquipmentAttributes();
                    return "EQUIPPED:" + itemName;
                }
                if (slot != 0) {
                    ItemStack prev0 = this.getInventory().getItem(0).copy();
                    this.getInventory().setItem(0, st.copy());
                    this.getInventory().setItem(slot, prev0);
                }
                this.getInventory().selected = 0;
                syncEquipmentAttributes();
                return "EQUIPPED:" + itemName;
            }
        }
        return "MISSING_ITEM:" + targetItem;
    }

    private String craftExactItem(String targetItem) {
        if (targetItem.isEmpty()) return "MISSING_TARGET";
        boolean hasTableNearby = isNearbyBlock(Blocks.CRAFTING_TABLE, 4);
        List<RecipeHolder<CraftingRecipe>> all = this.server.getRecipeManager().getAllRecipesFor(RecipeType.CRAFTING);
        for (RecipeHolder<CraftingRecipe> holder : all) {
            CraftingRecipe recipe = holder.value();
            ItemStack out = recipe.getResultItem(this.level().registryAccess());
            if (out.isEmpty()) continue;
            ResourceLocation outId = BuiltInRegistries.ITEM.getKey(out.getItem());
            String outName = outId.getPath().toLowerCase(Locale.ROOT);
            if (!outName.equals(targetItem)) continue;

            if (!recipe.canCraftInDimensions(2, 2) && !hasTableNearby) {
                return "MISSING_WORKSTATION:crafting_table";
            }
            NonNullList<Ingredient> ings = recipe.getIngredients();
            List<Integer> matchedSlots = new ArrayList<>();
            int[] usedPerSlot = new int[this.getInventory().getContainerSize()];
            boolean allMatched = true;
            for (Ingredient ing : ings) {
                if (ing.isEmpty()) continue;
                int foundSlot = -1;
                for (int slot = 0; slot < this.getInventory().getContainerSize(); slot++) {
                    ItemStack st = this.getInventory().getItem(slot);
                    if (!st.isEmpty() && st.getCount() > usedPerSlot[slot] && ing.test(st)) {
                        foundSlot = slot;
                        usedPerSlot[slot]++;
                        break;
                    }
                }
                if (foundSlot < 0) {
                    allMatched = false;
                    break;
                }
                matchedSlots.add(foundSlot);
            }
            if (!allMatched) continue;

            for (int slot : matchedSlots) {
                this.getInventory().removeItem(slot, 1);
            }
            ItemStack resultCopy = out.copy();
            if (!this.getInventory().add(resultCopy)) {
                this.drop(resultCopy, false);
            }
            CriteriaTriggers.INVENTORY_CHANGED.trigger(this, this.getInventory(), out.copy());
            syncEquipmentAttributes();
            return "CRAFTED:" + outName;
        }
        return "MISSING_PREREQS:" + targetItem;
    }

    private String smeltExactItem(String targetItem) {
        if (!isNearbyBlock(Blocks.FURNACE, 4) && !isNearbyBlock(Blocks.BLAST_FURNACE, 4) && !isNearbyBlock(Blocks.SMOKER, 4)) {
            return "MISSING_WORKSTATION:furnace";
        }
        int fuelSlot = -1;
        for (int slot = 0; slot < this.getInventory().getContainerSize(); slot++) {
            ItemStack st = this.getInventory().getItem(slot);
            if (st.isEmpty()) continue;
            String n = BuiltInRegistries.ITEM.getKey(st.getItem()).getPath().toLowerCase(Locale.ROOT);
            if (n.equals("coal") || n.equals("charcoal") || n.endsWith("_planks") || n.endsWith("_log")) {
                fuelSlot = slot;
                break;
            }
        }
        if (fuelSlot < 0) return "MISSING_FUEL";

        List<RecipeHolder<SmeltingRecipe>> all = this.server.getRecipeManager().getAllRecipesFor(RecipeType.SMELTING);
        for (RecipeHolder<SmeltingRecipe> holder : all) {
            SmeltingRecipe recipe = holder.value();
            ItemStack out = recipe.getResultItem(this.level().registryAccess());
            if (out.isEmpty()) continue;
            String outName = BuiltInRegistries.ITEM.getKey(out.getItem()).getPath().toLowerCase(Locale.ROOT);
            boolean matchesOut = targetItem.isEmpty() || outName.equals(targetItem);

            NonNullList<Ingredient> ings = recipe.getIngredients();
            if (ings.isEmpty()) continue;
            Ingredient ing = ings.get(0);
            int inSlot = -1;
            for (int slot = 0; slot < this.getInventory().getContainerSize(); slot++) {
                if (slot == fuelSlot && this.getInventory().getItem(slot).getCount() <= 1) continue;
                ItemStack st = this.getInventory().getItem(slot);
                if (st.isEmpty() || !ing.test(st)) continue;
                String inName = BuiltInRegistries.ITEM.getKey(st.getItem()).getPath().toLowerCase(Locale.ROOT);
                if (matchesOut || inName.equals(targetItem)) {
                    inSlot = slot;
                    break;
                }
            }
            if (inSlot < 0) continue;

            this.getInventory().removeItem(inSlot, 1);
            this.getInventory().removeItem(fuelSlot, 1);
            ItemStack res = out.copy();
            if (!this.getInventory().add(res)) {
                this.drop(res, false);
            }
            CriteriaTriggers.INVENTORY_CHANGED.trigger(this, this.getInventory(), out.copy());
            return "SMELTED:" + outName;
        }
        return "MISSING_PREREQS:" + targetItem;
    }

    private String equipBestGear() {
        int bestWeaponSlot = -1;
        float bestWeaponScore = -1.0f;
        int bestPickSlot = -1;
        float bestPickScore = -1.0f;
        int shieldSlot = -1;
        EnumMap<EquipmentSlot, Integer> bestArmorSlot = new EnumMap<>(EquipmentSlot.class);
        EnumMap<EquipmentSlot, Integer> bestArmorVal = new EnumMap<>(EquipmentSlot.class);

        for (int slot = 0; slot < 36; slot++) {
            ItemStack st = this.getInventory().getItem(slot);
            if (st.isEmpty()) continue;
            if (st.getItem() instanceof SwordItem sw) {
                float sc = 10.0f + sw.getDamage();
                if (sc > bestWeaponScore) { bestWeaponScore = sc; bestWeaponSlot = slot; }
            } else if (st.getItem() instanceof AxeItem ax) {
                float sc = 5.0f + ax.getAttackDamage();
                if (sc > bestWeaponScore) { bestWeaponScore = sc; bestWeaponSlot = slot; }
            } else if (st.getItem() instanceof PickaxeItem pk) {
                float sc = pk.getTier().getLevel() + 1.0f;
                if (sc > bestPickScore) { bestPickScore = sc; bestPickSlot = slot; }
            } else if (st.getItem() instanceof ShieldItem && shieldSlot < 0) {
                shieldSlot = slot;
            } else if (st.getItem() instanceof ArmorItem arm) {
                EquipmentSlot es = arm.getEquipmentSlot();
                int def = arm.getDefense();
                if (def > bestArmorVal.getOrDefault(es, -1)) {
                    bestArmorVal.put(es, def);
                    bestArmorSlot.put(es, slot);
                }
            }
        }

        boolean equippedAny = false;
        int chosenMain = bestWeaponSlot >= 0 ? bestWeaponSlot : bestPickSlot;
        if (chosenMain >= 0 && chosenMain != 0) {
            ItemStack prev0 = this.getInventory().getItem(0).copy();
            this.getInventory().setItem(0, this.getInventory().getItem(chosenMain).copy());
            this.getInventory().setItem(chosenMain, prev0);
            this.getInventory().selected = 0;
            equippedAny = true;
        } else if (chosenMain == 0 && this.getInventory().selected != 0) {
            this.getInventory().selected = 0;
            equippedAny = true;
        }
        if (shieldSlot >= 0 && this.getOffhandItem().isEmpty()) {
            ItemStack sh = this.getInventory().removeItem(shieldSlot, 1);
            this.setItemSlot(EquipmentSlot.OFFHAND, sh);
            equippedAny = true;
        }
        for (var entry : bestArmorSlot.entrySet()) {
            EquipmentSlot es = entry.getKey();
            int src = entry.getValue();
            ItemStack curArmor = this.getItemBySlot(es);
            int curDef = (curArmor.getItem() instanceof ArmorItem ca) ? ca.getDefense() : 0;
            if (bestArmorVal.get(es) > curDef) {
                ItemStack newArmor = this.getInventory().removeItem(src, 1);
                if (!curArmor.isEmpty()) this.getInventory().add(curArmor.copy());
                this.setItemSlot(es, newArmor);
                equippedAny = true;
            }
        }
        syncEquipmentAttributes();
        return equippedAny ? "EQUIPPED" : "NOTHING_TO_EQUIP";
    }
}
