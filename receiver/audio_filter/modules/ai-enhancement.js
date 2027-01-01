(function (root) {
    'use strict';

    // Both functions are serialized into the AI worker and must stay self-contained.
    function processRnnoiseHop(state, hop, denoise) {
        const RN_VAD_THRESHOLD = 0.3;
        const inputBoost = state.inputBoost || 1;
        let peak = 0;
        for (let i = 0; i < hop.length; i++) peak = Math.max(peak, Math.abs(hop[i]));
        if (peak > state.aiEnvelope) state.aiEnvelope = state.aiEnvelope * 0.6 + peak * 0.4;
        else state.aiEnvelope = state.aiEnvelope * 0.85 + peak * 0.15;
        state.aiEnvelope = Math.max(state.aiEnvelope, 0.0005);

        if (state.rnVadProbability >= RN_VAD_THRESHOLD) state.rnVadHangFrames = 1;
        else state.rnVadHangFrames = Math.max(0, (state.rnVadHangFrames || 0) - 1);
        let targetGain = state.rnVadHangFrames > 0 ? state.rnTarget / state.aiEnvelope : 1;
        targetGain = Math.max(1, Math.min(targetGain, state.rnMaxBoost));
        const startGain = state.aiLastGain;
        const frame = new Float32Array(hop.length);
        for (let i = 0; i < hop.length; i++) {
            frame[i] = hop[i] * inputBoost * (startGain + (targetGain - startGain) * (i / hop.length));
        }
        state.aiLastGain = targetGain;

        const result = denoise(frame);
        const processed = result.frame;
        state.rnVadProbability = Number.isFinite(result.vadProbability) ? result.vadProbability : 0;
        const delayedDry = state.rnDry.splice(0, hop.length);
        while (delayedDry.length < hop.length) delayedDry.push(0);
        for (let i = 0; i < hop.length; i++) state.rnDry.push(hop[i]);

        for (let i = 0; i < processed.length; i++) {
            const gain = startGain + (targetGain - startGain) * (i / hop.length);
            state.pendingOut.push((processed[i] / (inputBoost * gain)) * state.rnWetMix + delayedDry[i] * (1 - state.rnWetMix));
        }
    }

    async function loadRnnoiseEngine(scope, basePath, config) {
        const Module = (await import(basePath + 'rnnoise-sync.js')).default();
        const statePtr = Module._rnnoise_create(0);
        const inPtr = Module._malloc(config.hopSize * 4);
        const outPtr = Module._malloc(config.hopSize * 4);

        function denoise(frame) {
            for (let i = 0; i < frame.length; i++) Module.HEAPF32[inPtr / 4 + i] = frame[i] * 32768;
            const vadProbability = Module._rnnoise_process_frame(statePtr, outPtr, inPtr);
            const output = new Float32Array(frame.length);
            for (let i = 0; i < frame.length; i++) output[i] = Module.HEAPF32[outPtr / 4 + i] / 32768;
            return { frame: output, vadProbability: vadProbability };
        }

        return {
            createState: function () {
                return { aiEnvelope: 0.01, aiLastGain: 1, rnVadProbability: 0, rnVadHangFrames: 0, rnDry: [] };
            },
            process: function (state, hop) { processRnnoiseHop(state, hop, denoise); }
        };
    }

    root.AudioFilterModules = root.AudioFilterModules || {};
    root.AudioFilterModules.aiEnhancement = {
        engine: { functions: [processRnnoiseHop], load: loadRnnoiseEngine }
    };
})(window);
