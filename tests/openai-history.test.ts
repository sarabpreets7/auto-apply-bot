import { describe, expect, it } from 'vitest';
import { podarHistoricoOpenAI } from '../src/agente';

describe('podarHistoricoOpenAI', () => {
  it('remove function_call_output orfao quando a janela corta o function_call correspondente', () => {
    const history = [
      { role: 'user', content: 'inicio' },
      { type: 'message', content: [{ type: 'output_text', text: 'old' }] },
      { type: 'function_call', call_id: 'call_cortado', name: 'tool_a', arguments: '{}' },
      { type: 'function_call', call_id: 'call_ok', name: 'tool_b', arguments: '{}' },
      { type: 'function_call_output', call_id: 'call_cortado', output: 'a' },
      { type: 'function_call_output', call_id: 'call_ok', output: 'b' },
      { type: 'message', content: [{ type: 'output_text', text: 'fim' }] },
    ];

    const podado = podarHistoricoOpenAI(history, 5);

    expect(podado).toEqual([
      { role: 'user', content: 'inicio' },
      { type: 'function_call', call_id: 'call_ok', name: 'tool_b', arguments: '{}' },
      { type: 'function_call_output', call_id: 'call_ok', output: 'b' },
      { type: 'message', content: [{ type: 'output_text', text: 'fim' }] },
    ]);
  });

  it('remove function_call sem output quando a janela corta o output correspondente', () => {
    const history = [
      { role: 'user', content: 'inicio' },
      { type: 'function_call', call_id: 'call_sem_output', name: 'tool_a', arguments: '{}' },
      { type: 'message', content: [{ type: 'output_text', text: 'fim' }] },
      { type: 'function_call', call_id: 'call_ok', name: 'tool_b', arguments: '{}' },
      { type: 'function_call_output', call_id: 'call_ok', output: 'b' },
    ];

    const podado = podarHistoricoOpenAI(history, 4);

    expect(podado).toEqual([
      { role: 'user', content: 'inicio' },
      { type: 'message', content: [{ type: 'output_text', text: 'fim' }] },
      { type: 'function_call', call_id: 'call_ok', name: 'tool_b', arguments: '{}' },
      { type: 'function_call_output', call_id: 'call_ok', output: 'b' },
    ]);
  });
});
