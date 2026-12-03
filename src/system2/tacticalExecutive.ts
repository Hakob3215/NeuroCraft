import type { Bot } from 'mineflayer';
import {
  CognitiveDecision,
  ReflexInterruptEvent,
  SanitizedWorldState,
  SubGoalSkillType,
  SubGoalSpec,
  Vector3D,
} from '../types';
import { cleanMcName, mapBlockNameToCanonicalId } from './mcVocab';
import { VLACompanionClient } from './vlaClient';

export interface SubGoalExecutionResult {
  status: 'completed' | 'stalled' | 'hazard' | 'infeasible' | 'timeout';
  summary: string;
  ticksExecuted: number;
  feasibility: number;
  stateValue: number;
}

export interface TacticalExecutiveDeps {
  getBot: () => Bot | null;
  getWorldState: () => SanitizedWorldState;
  setActiveMotorTarget: (pos: Vector3D | null) => void;
  setActiveTargetBlock: (blockName: string | null) => void;
  executeMCPTool: (toolName: string, args: Record<string, any>) => Promise<{ success: boolean; summary: string }>;
  vlaClient: VLACompanionClient;
  getExploreMode?: () => boolean;
  consumePendingHazard?: () => ReflexInterruptEvent | null;
  tickMs?: number;
}

const COMBINATORIAL_GUI_TOOLS = new Set([
  'craft_item',
  'smelt_item',
  'equip_armor_or_item',
  'manage_chest',
  'lookup_recipe',
  'drop_item',
]);

function dist3D(a: Vector3D, b: Vector3D): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/**
 * Brain 2 — Tactical Executive (~1–2 Hz oversight driving 20 Hz Brain 1 Motor Policy).
 *
 * Responsibilities:
 *  - Executes combinatorial GUI / recipe / inventory MCP primitives strictly without auto-crafting crutches.
 *  - Compiles Brain 3 SubGoalSpec -> frozen GoalSpec + dynamic `target_block_id` channel.
 *  - Evaluates SayCan feasibility via Brain 1 before committing physical execution.
 *  - Runs 20 Hz closed-loop Brain 1 ticks while supervising progress, stalls, timeouts, and read-only hazards.
 */
export class TacticalExecutive {
  private readonly deps: TacticalExecutiveDeps;
  private readonly minFeasibilityThreshold: number;
  private readonly stallCheckTicks: number;

  constructor(
    deps: TacticalExecutiveDeps,
    options?: { minFeasibilityThreshold?: number; stallCheckTicks?: number }
  ) {
    this.deps = deps;
    this.minFeasibilityThreshold = options?.minFeasibilityThreshold ?? 0.08;
    this.stallCheckTicks = Math.max(10, options?.stallCheckTicks ?? 40);
  }

  /**
   * Compiles a Brain 3 SubGoalSpec (or legacy CognitiveDecision toolCall) into a stationary
   * frozen GoalSpec for Brain 1 conditioning and sets the dynamic `matches_target_block` target.
   */
  public compileSubGoal(subGoal: SubGoalSpec, state: SanitizedWorldState) {
    const targetName = subGoal.target_block_or_entity
      ? cleanMcName(subGoal.target_block_or_entity)
      : undefined;

    let resolvedTargetPos = subGoal.target_pos ?? null;
    if (!resolvedTargetPos && targetName) {
      const entityMatch = (state.visibleEntities || []).find(
        (e) => cleanMcName(e.name) === targetName || e.username === subGoal.target_block_or_entity
      );
      if (entityMatch) {
        resolvedTargetPos = entityMatch.position;
      } else {
        const blockMatch = (state.nearbyNotableBlocks || []).find(
          (b) => cleanMcName(b.name) === targetName
        );
        if (blockMatch) {
          resolvedTargetPos = blockMatch.position;
        }
      }
    }

    const goalSpec = this.deps.vlaClient.buildGoalSpec({
      skillType: subGoal.skill_type,
      targetName: targetName || null,
      botPos: state.position,
      targetPos: resolvedTargetPos,
    });

    const targetBlockId = targetName ? mapBlockNameToCanonicalId(targetName) : 0;
    return {
      goalSpec,
      targetName: targetName || null,
      targetBlockId,
      resolvedTargetPos,
    };
  }

  /**
   * Queries Brain 1's Value & Feasibility heads (SayCan grounding) for a candidate sub-goal.
   */
  public async evaluateCandidateFeasibility(
    subGoal: SubGoalSpec
  ): Promise<{ feasibility: number; stateValue: number }> {
    const bot = this.deps.getBot();
    const state = this.deps.getWorldState();
    if (!bot?.entity) {
      return { feasibility: 0.5, stateValue: 0.0 };
    }
    const { goalSpec } = this.compileSubGoal(subGoal, state);
    const res = await this.deps.vlaClient.queryFeasibility(bot, goalSpec);
    if (!res) {
      return { feasibility: 0.5, stateValue: 0.0 };
    }
    return { feasibility: res.feasibility, stateValue: res.state_value };
  }

  /**
   * Executes one Brain 3 decision: either an atomic combinatorial GUI MCP call
   * (without auto-prereqs) or a closed-loop 20 Hz Brain 1 motor sub-goal.
   */
  public async executeDecision(
    decision: CognitiveDecision,
    abortSignal?: AbortSignal
  ): Promise<{ success: boolean; result: SubGoalExecutionResult }> {
    // 1. Atomic combinatorial GUI / Recipe Book MCP calls remain owned by Brain 2
    if (decision.subGoal?.mcp_tool_call) {
      const { name, arguments: args } = decision.subGoal.mcp_tool_call;
      const safeArgs = name === 'craft_item' ? { ...(args || {}), allowAutoPrereqs: false } : args || {};
      const mcpRes = await this.deps.executeMCPTool(name, safeArgs);
      return {
        success: mcpRes.success,
        result: {
          status: mcpRes.success ? 'completed' : 'stalled',
          summary: mcpRes.summary,
          ticksExecuted: 0,
          feasibility: 1.0,
          stateValue: 0.0,
        },
      };
    }

    if (
      decision.toolCall &&
      COMBINATORIAL_GUI_TOOLS.has(decision.toolCall.name) &&
      !decision.subGoal
    ) {
      const safeArgs =
        decision.toolCall.name === 'craft_item'
          ? { ...(decision.toolCall.arguments || {}), allowAutoPrereqs: false }
          : decision.toolCall.arguments || {};
      const mcpRes = await this.deps.executeMCPTool(decision.toolCall.name, safeArgs);
      return {
        success: mcpRes.success,
        result: {
          status: mcpRes.success ? 'completed' : 'stalled',
          summary: mcpRes.summary,
          ticksExecuted: 0,
          feasibility: 1.0,
          stateValue: 0.0,
        },
      };
    }

    // 2. If a non-GUI legacy MCP toolCall was returned without subGoal, execute via existing MCP bridge
    if (decision.toolCall && !decision.subGoal) {
      const mcpRes = await this.deps.executeMCPTool(
        decision.toolCall.name,
        decision.toolCall.arguments || {}
      );
      return {
        success: mcpRes.success,
        result: {
          status: mcpRes.success ? 'completed' : 'stalled',
          summary: mcpRes.summary,
          ticksExecuted: 0,
          feasibility: 1.0,
          stateValue: 0.0,
        },
      };
    }

    const subGoal = decision.subGoal;
    if (!subGoal) {
      return {
        success: true,
        result: {
          status: 'completed',
          summary: 'No sub-goal required execution.',
          ticksExecuted: 0,
          feasibility: 1.0,
          stateValue: 0.0,
        },
      };
    }

    return await this.runSubGoalClosedLoop(subGoal, abortSignal);
  }

  /**
   * Drives Brain 1 at 20 Hz until sub-goal completion, feasibility collapse, stall, hazard, or timeout.
   */
  public async runSubGoalClosedLoop(
    subGoal: SubGoalSpec,
    abortSignal?: AbortSignal
  ): Promise<{ success: boolean; result: SubGoalExecutionResult }> {
    const bot = this.deps.getBot();
    const initialState = this.deps.getWorldState();
    const { goalSpec, targetName, resolvedTargetPos } = this.compileSubGoal(subGoal, initialState);

    this.deps.setActiveTargetBlock(targetName);
    this.deps.setActiveMotorTarget(resolvedTargetPos);

    let lastFeas = 0.5;
    let lastValue = 0.0;
    try {
      if (bot?.entity) {
        const preCheck = await this.deps.vlaClient.queryFeasibility(bot, goalSpec);
        if (preCheck) {
          lastFeas = preCheck.feasibility;
          lastValue = preCheck.state_value;
          if (preCheck.feasibility < this.minFeasibilityThreshold) {
            return {
              success: false,
              result: {
                status: 'infeasible',
                summary: `Brain 1 feasibility ${preCheck.feasibility.toFixed(2)} below threshold ${this.minFeasibilityThreshold} for ${subGoal.skill_type}(${targetName || 'none'}).`,
                ticksExecuted: 0,
                feasibility: preCheck.feasibility,
                stateValue: preCheck.state_value,
              },
            };
          }
        }
      }

      const maxTicks = Math.max(10, Math.min(600, subGoal.timeout_ticks ?? 160));
      const tickMs = this.deps.tickMs ?? 50;
      const startInv = this.countInventory(initialState);
      let anchorPos = { ...initialState.position };
      let ticksSinceProgress = 0;

      for (let tick = 1; tick <= maxTicks; tick++) {
        if (abortSignal?.aborted) {
          return {
            success: false,
            result: {
              status: 'stalled',
              summary: `Sub-goal ${subGoal.skill_type} aborted by System 2.`,
              ticksExecuted: tick - 1,
              feasibility: lastFeas,
              stateValue: lastValue,
            },
          };
        }

        const hazard = this.deps.consumePendingHazard?.();
        if (hazard && hazard.severity === 'CRITICAL') {
          return {
            success: false,
            result: {
              status: 'hazard',
              summary: `Critical hazard interrupt (${hazard.hazard}): ${hazard.details}`,
              ticksExecuted: tick - 1,
              feasibility: lastFeas,
              stateValue: lastValue,
            },
          };
        }

        const liveBot = this.deps.getBot();
        const curState = this.deps.getWorldState();
        if (!liveBot?.entity) {
          return {
            success: false,
            result: {
              status: 'stalled',
              summary: 'Bot entity unavailable during closed-loop execution.',
              ticksExecuted: tick - 1,
              feasibility: lastFeas,
              stateValue: lastValue,
            },
          };
        }

        // Check target completion predicate (~1-2Hz + every tick lightweight checks)
        if (this.checkSubGoalCompleted(subGoal, initialState, curState, startInv, resolvedTargetPos)) {
          return {
            success: true,
            result: {
              status: 'completed',
              summary: `Completed sub-goal ${subGoal.skill_type}(${targetName || ''}) in ${tick - 1} ticks.`,
              ticksExecuted: tick - 1,
              feasibility: lastFeas,
              stateValue: lastValue,
            },
          };
        }

        // Recompute relative goal vector dynamically each tick
        const dynamicGoal = this.compileSubGoal(subGoal, curState).goalSpec;
        const action = await this.deps.vlaClient.stepMotorPolicy(
          liveBot,
          dynamicGoal,
          this.deps.getExploreMode?.() ?? true
        );
        if (!action) {
          return {
            success: false,
            result: {
              status: 'stalled',
              summary: 'Brain 1 daemon did not return a motor step.',
              ticksExecuted: tick - 1,
              feasibility: lastFeas,
              stateValue: lastValue,
            },
          };
        }
        lastFeas = action.feasibility;
        lastValue = action.state_value;

        await this.deps.vlaClient.executeSingleTickAction(liveBot, action, {
          abortSignal,
        });
        if (tickMs > 0) {
          await new Promise((r) => setTimeout(r, tickMs));
        }

        // ~2 Hz progress & stall check (every 10 ticks = 500ms)
        if (tick % 10 === 0) {
          const afterState = this.deps.getWorldState();
          const moved = dist3D(afterState.position, anchorPos);
          const curInv = this.countInventory(afterState);
          const gainedItem = targetName ? (curInv.get(targetName) || 0) > (startInv.get(targetName) || 0) : false;
          if (moved >= 0.45 || gainedItem) {
            anchorPos = { ...afterState.position };
            ticksSinceProgress = 0;
          } else {
            ticksSinceProgress += 10;
            if (ticksSinceProgress >= this.stallCheckTicks) {
              return {
                success: false,
                result: {
                  status: 'stalled',
                  summary: `Stalled on ${subGoal.skill_type}(${targetName || ''}) for ${ticksSinceProgress} ticks.`,
                  ticksExecuted: tick,
                  feasibility: lastFeas,
                  stateValue: lastValue,
                },
              };
            }
          }
        }
      }

      return {
        success: false,
        result: {
          status: 'timeout',
          summary: `Sub-goal ${subGoal.skill_type}(${targetName || ''}) timed out after ${maxTicks} ticks.`,
          ticksExecuted: maxTicks,
          feasibility: lastFeas,
          stateValue: lastValue,
        },
      };
    } finally {
      this.deps.setActiveTargetBlock(null);
      this.deps.setActiveMotorTarget(null);
    }
  }

  private countInventory(state: SanitizedWorldState): Map<string, number> {
    const counts = new Map<string, number>();
    for (const item of state.inventory || []) {
      const k = cleanMcName(item.name);
      counts.set(k, (counts.get(k) || 0) + (item.count || 0));
    }
    return counts;
  }

  private checkSubGoalCompleted(
    subGoal: SubGoalSpec,
    initialState: SanitizedWorldState,
    curState: SanitizedWorldState,
    startInv: Map<string, number>,
    targetPos: Vector3D | null
  ): boolean {
    const targetName = subGoal.target_block_or_entity ? cleanMcName(subGoal.target_block_or_entity) : '';
    const skill: SubGoalSkillType = subGoal.skill_type;

    if (skill === 'navigate' && targetPos) {
      return dist3D(curState.position, targetPos) <= 2.2;
    }
    if (skill === 'mine' && targetName) {
      const curCount = this.countInventory(curState).get(targetName) || 0;
      const startCount = startInv.get(targetName) || 0;
      return curCount > startCount;
    }
    if (skill === 'combat' && targetName) {
      const hadEntity = (initialState.visibleEntities || []).some((e) => cleanMcName(e.name) === targetName);
      const stillVisible = (curState.visibleEntities || []).some(
        (e) => cleanMcName(e.name) === targetName && e.distance < 16
      );
      return hadEntity && !stillVisible;
    }
    if (skill === 'flee') {
      const nearbyHostile = (curState.visibleEntities || []).some(
        (e) => e.type === 'hostile' && e.distance < 12
      );
      return !nearbyHostile;
    }
    return false;
  }
}
