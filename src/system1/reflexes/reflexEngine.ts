import { HazardType, ReflexInterruptEvent, SanitizedWorldState } from '../../types';

/**
 * v3 Read-Only Hazard Monitor (formerly ReflexEngine).
 * Detects immediate environmental/health hazards at 20Hz and emits ReflexInterruptEvent
 * signals so Brain 2/3 can replan or issue a `flee`/`interact` SubGoalSpec to Brain 1.
 *
 * Strictly zero motor overrides: Brain 1 (RecurrentMotorPolicy) owns 100% of 20Hz physical control.
 */
export class ReflexEngine {
  private lastHealth: number | null = null;
  private activeHazard: HazardType | null = null;
  private lastInterruptTime = 0;

  constructor(
    private readonly bot: any,
    _camera: any,
    _combat: any,
    _inventory: any,
    private readonly onReflexInterrupt: (event: ReflexInterruptEvent) => void
  ) {}

  public getActiveHazard(): HazardType | null {
    return this.activeHazard;
  }

  /**
   * Synchronous 20Hz hazard detection (<1ms). Emits read-only alerts without touching bot controls.
   */
  public evaluateTick(state: SanitizedWorldState): void {
    if (!this.bot?.entity) return;

    const now = Date.now();
    const currentHealth = this.bot.health ?? state.health ?? 20;

    if (this.lastHealth === null) {
      this.lastHealth = currentHealth;
      return;
    }

    const healthDrop = this.lastHealth - currentHealth;
    this.lastHealth = currentHealth;

    // 1. CRITICAL: Creeper fuse or close proximity (when not already in combat)
    const inActiveCombat = state.activeSubtask?.toolName === 'engage_combat';
    const closeCreeper = !inActiveCombat
      ? (state.visibleEntities || []).find((e) => {
          if (!e.name?.toLowerCase().includes('creeper')) return false;
          const rawEnt = this.bot?.entities?.[e.id];
          const isIgnited = rawEnt?.metadata?.[16] === 1 || rawEnt?.metadata?.[18] === true;
          return e.distance < 4.5 || (isIgnited && e.distance < 6.0);
        })
      : undefined;
    if (closeCreeper) {
      this.emitHazard(
        'CREEPER_FUSE',
        'CRITICAL',
        `Creeper detected at ${closeCreeper.distance.toFixed(1)}m.`
      );
      return;
    }

    // 2. CRITICAL: Lava contact
    if (state.isInLava) {
      this.emitHazard('LAVA_CONTACT', 'CRITICAL', 'Bot is in lava.');
      return;
    }

    // 3. HIGH: Drowning underwater
    if (state.isInWater && state.oxygen <= 6) {
      this.emitHazard('DROWNING', 'HIGH', 'Low oxygen underwater.');
      return;
    }

    // 4. HIGH: Sudden damage spike outside active Brain 1 motor execution
    const inMotorControl = Boolean((this.bot as any)?._vlaMotorControlActive);
    if (healthDrop >= 2.5 && !inMotorControl) {
      this.emitHazard(
        'SUDDEN_DAMAGE',
        'HIGH',
        `Took ${healthDrop.toFixed(1)} sudden damage.`
      );
      return;
    }

    if (now - this.lastInterruptTime > 2500) {
      this.activeHazard = null;
    }
  }

  private emitHazard(
    hazard: HazardType,
    severity: 'CRITICAL' | 'HIGH' | 'MEDIUM',
    details: string
  ): void {
    const now = Date.now();
    this.activeHazard = hazard;
    if (now - this.lastInterruptTime > 1200) {
      this.lastInterruptTime = now;
      this.onReflexInterrupt({
        hazard,
        severity,
        details,
        position: {
          x: this.bot.entity.position.x,
          y: this.bot.entity.position.y,
          z: this.bot.entity.position.z,
        },
        timestamp: now,
      });
    }
  }
}
