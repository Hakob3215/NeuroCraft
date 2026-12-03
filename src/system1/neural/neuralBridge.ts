import { CONFIG } from '../../config';
import { logVerbose } from '../../logger';

export interface NeuralLLMOutput {
  content: string;
  tokens_generated: number;
  latency_ms: number;
  tokens_per_sec: number;
}

/**
 * IPC bridge connecting Brain 2/3 to the RTX 5060 Local Neural Daemon
 * (neural_lab/neural_daemon.py listening on http://127.0.0.1:8765).
 */
export class NeuralBridgeClient {
  private readonly baseUrl: string;
  private readonly fetchFn: typeof fetch;
  private isDaemonOnline = false;
  private lastHealthCheck = 0;

  constructor(baseUrl?: string, fetchImpl?: typeof fetch) {
    this.baseUrl = baseUrl || CONFIG.llm.neuralDaemonUrl || 'http://127.0.0.1:8765';
    this.fetchFn = fetchImpl || globalThis.fetch.bind(globalThis);
  }

  public async checkHealth(force = false): Promise<boolean> {
    const now = Date.now();
    if (!force && now - this.lastHealthCheck < 5000 && this.isDaemonOnline) {
      return this.isDaemonOnline;
    }
    this.lastHealthCheck = now;
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 2500);
      const res = await this.fetchFn(`${this.baseUrl}/health`, { signal: controller.signal });
      clearTimeout(timeout);
      this.isDaemonOnline = res.ok;
      return this.isDaemonOnline;
    } catch {
      if (this.isDaemonOnline) {
        return true;
      }
      this.isDaemonOnline = false;
      return false;
    }
  }

  /**
   * Queries the RTX 5060 Brain 3 LLM (/llm/chat or /brain3/plan) for strategic decisions.
   */
  public async generateLocalSLMResponse(
    systemPrompt: string,
    userPrompt: string,
    maxNewTokens = 320,
    repetitionPenalty = 1.1,
    temperature?: number,
    topP?: number,
    doSample?: boolean,
    botId = 'default'
  ): Promise<NeuralLLMOutput | null> {
    if (!(await this.checkHealth())) return null;

    try {
      const defaultTemp = process.env.SLM_TEMPERATURE ? parseFloat(process.env.SLM_TEMPERATURE) : 0.0;
      const defaultTopP = process.env.SLM_TOP_P ? parseFloat(process.env.SLM_TOP_P) : 1.0;
      const defaultSample = process.env.SLM_DO_SAMPLE === 'true' || defaultTemp > 0.0;

      const effectiveTemp = temperature !== undefined ? temperature : defaultTemp;
      const effectiveTopP = topP !== undefined ? topP : defaultTopP;
      const effectiveSample = doSample !== undefined ? doSample : (defaultSample || effectiveTemp > 0.0);

      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 35000);
      const res = await this.fetchFn(`${this.baseUrl}/llm/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          system_prompt: systemPrompt,
          user_prompt: userPrompt,
          max_new_tokens: maxNewTokens,
          repetition_penalty: repetitionPenalty,
          temperature: effectiveTemp,
          top_p: effectiveTopP,
          do_sample: effectiveSample,
          bot_id: botId,
        }),
      });
      clearTimeout(timeout);
      if (!res.ok) return null;
      const out = (await res.json()) as NeuralLLMOutput;
      console.log(
        `[RTX 5060 Brain 3] Generated ${out.tokens_generated} tokens in ${out.latency_ms}ms (${out.tokens_per_sec} tok/s)`
      );
      logVerbose(
        'LOCAL_GPU_SLM',
        `Generated ${out.tokens_generated} tokens in ${out.latency_ms}ms (${out.tokens_per_sec} tok/s)`,
        out.content
      );
      return out;
    } catch (err: any) {
      logVerbose('LOCAL_GPU_SLM_ERROR', `Local GPU Brain 3 request failed or timed out: ${err?.message || err}`);
      return null;
    }
  }
}

export const sharedNeuralBridge = new NeuralBridgeClient();
