(function (root) {
    'use strict';

    function createNoiseReductionState(sampleRate, fft) {
        const size = 1024, hop = 512, bands = 24, powers = hop + bands;
        const table = [0.821569979, 1.02016997, 1.20460999, 1.37533998, 1.53363001,
            1.68092, 1.81865001, 1.94810998, 2.07037997, 2.18637991,
            2.29688001, 2.40254998, 2.50391006, 2.60143995, 2.69550991,
            2.78646994, 2.87457991, 2.96015, 3.04332995, 3.12431002, 3.20325994];
        const lower = new Uint16Array(hop), upperWeight = new Float32Array(hop);
        const window = new Float32Array(size), previous = new Float32Array(hop);
        const tail = new Float32Array(hop), real = new Float32Array(size), imag = new Float32Array(size);
        const power = new Float32Array(powers), mask = new Float32Array(powers);
        const floor = new Float32Array(powers), noise = new Float32Array(powers).fill(1);
        const enhanced = new Float32Array(powers).fill(1), gain = new Float32Array(powers).fill(1);
        const xi = new Float32Array(powers).fill(1), nu = new Float32Array(powers).fill(1);
        const smoothedXi = new Float32Array(powers), smoothedPower = new Float32Array(hop);
        const minimum = new Float32Array(hop), alternate = new Float32Array(hop);
        let frames = 0, minimumCounter = 0;

        function coordinate(frequency) {
            return frequency * 0.0001 + Math.atan(frequency * 0.00074) * 13.1 +
                Math.atan(frequency * frequency * 1.85e-8) * 2.24;
        }
        const spacing = coordinate(sampleRate * 0.5) / 23;
        for (let i = 0; i < hop; i++) {
            const value = coordinate(i * sampleRate / size) / spacing;
            lower[i] = Math.floor(value);
            upperWeight[i] = value - lower[i];
        }
        for (let i = 0; i < size; i++) {
            const u = 4 * i / size;
            const distance = u < 1 ? u : u < 2 ? 2 - u : u < 3 ? u - 2 : 4 - u;
            const taper = 0.5 - 0.5 * Math.cos(distance * 1.2719030380249023 * Math.PI / 2);
            const shaped = taper * taper;
            window[i] = Math.sqrt(u >= 1 && u < 3 ? 1 - shaped : shaped);
        }

        function mapBands(values) {
            values.fill(0, hop);
            for (let i = 0; i < hop; i++) {
                const index = hop + lower[i], weight = upperWeight[i];
                values[index] += values[i] * (1 - weight);
                values[index + 1] += values[i] * weight;
            }
        }
        function interpolate(values) {
            for (let i = 0; i < hop; i++) {
                const index = hop + lower[i], weight = upperWeight[i];
                values[i] = (1 - weight) * values[index] + weight * values[index + 1];
            }
        }
        function speechGain(signal, excess) {
            const ratio = signal / (signal + 1), value = (excess + 1) * ratio;
            const index = Math.floor(value * 2);
            let factor;
            if (index > 19) factor = 1 + 0.1296 / value;
            else if (index < 0) factor = 1;
            else {
                const fraction = value * 2 - index;
                factor = ((1 - fraction) * table[index] + fraction * table[index + 1]) / Math.sqrt(value + 0.0001);
            }
            return Math.min(ratio * factor, 1);
        }
        function process(input, offset, output, level, outputGain) {
            const count = frames + 1;
            const alpha = Math.max(count <= 20000 ? 1 / count : 0.03, 0.03);
            const oldWeight = count <= 33 ? 1 - alpha : 0.97;
            frames = Math.min(count, 20000);
            minimumCounter++;
            for (let i = 0; i < hop; i++) {
                real[i] = previous[i] * window[i];
                previous[i] = input[offset + i] * 32768;
                real[i + hop] = previous[i] * window[i + hop];
            }
            imag.fill(0);
            fft(real, imag, false);
            power[0] = real[0] * real[0] + real[hop] * real[hop];
            for (let i = 1; i < hop; i++) power[i] = real[i] * real[i] + imag[i] * imag[i];
            mapBands(power);
            for (let i = 1; i < hop - 1; i++) {
                smoothedPower[i] = 0.8 * smoothedPower[i] + 0.05 * power[i - 1] +
                    0.1 * power[i] + 0.05 * power[i + 1];
            }
            smoothedPower[0] = 0.8 * smoothedPower[0] + 0.2 * power[0];
            smoothedPower[hop - 1] = 0.8 * smoothedPower[hop - 1] + 0.2 * power[hop - 1];
            const interval = frames <= 9 ? 0 : frames <= 49 ? 5 : frames <= 99 ? 10 :
                frames < 1000 ? 15 : frames <= 9999 ? 20 : 25;
            const refresh = minimumCounter > interval;
            if (refresh) minimumCounter = 0;
            for (let i = 0; i < hop; i++) {
                if (refresh) {
                    minimum[i] = Math.min(smoothedPower[i], alternate[i]);
                    alternate[i] = smoothedPower[i];
                } else {
                    minimum[i] = Math.min(smoothedPower[i], minimum[i]);
                    alternate[i] = Math.min(smoothedPower[i], alternate[i]);
                }
                let flag = 0.4 * smoothedPower[i] > minimum[i] + 20;
                if (frames <= 9 && i > 0 && i < hop - 1) flag = false;
                if (!flag || power[i] < noise[i]) noise[i] = Math.max(0, oldWeight * noise[i] + alpha * power[i]);
            }
            mapBands(noise);
            if (frames === 1) enhanced.set(power);
            for (let i = 0; i < powers; i++) {
                const denominator = noise[i] + 1;
                const excess = Math.min(power[i] / denominator - 1, 100);
                const ratio = enhanced[i] / (denominator + enhanced[i]);
                const weight = ratio * ratio * 0.89 + 0.1;
                nu[i] = excess;
                xi[i] = Math.min(Math.max(excess, 0) * weight + (1 - weight) * enhanced[i] / denominator, 100);
            }
            smoothedXi[0] = 0.7 * smoothedXi[0] + 0.3 * xi[0];
            for (let i = 1; i < hop - 1; i++) {
                smoothedXi[i] = 0.7 * smoothedXi[i] + 0.15 * xi[i] + 0.075 * (xi[i - 1] + xi[i + 1]);
            }
            for (let i = hop - 1; i < powers; i++) smoothedXi[i] = 0.7 * smoothedXi[i] + 0.3 * xi[i];
            let mean = 0;
            for (let i = hop; i < powers; i++) mean += smoothedXi[i];
            mean /= bands;
            const factor = 0.1 + 0.899 / (1 + 0.15 / mean);
            const levelPower = Math.exp(-level * 0.2302584946155548);
            for (let i = hop; i < powers; i++) {
                const value = (nu[i] + 1) * xi[i] / (xi[i] + 1);
                const currentGain = speechGain(xi[i], nu[i]);
                floor[i] = Math.sqrt(levelPower * noise[i]) / Math.sqrt(noise[i] + 1);
                gain[i] = currentGain;
                enhanced[i] = 0.2 * enhanced[i] + 0.8 * power[i] * currentGain * currentGain;
                const absence = 1 - factor * (0.199 + 0.8 / (1 + 0.15 / smoothedXi[i]));
                const odds = absence / (1 - absence) * (xi[i] + 1);
                mask[i] = 1 / (1 + odds * Math.exp(-value));
            }
            interpolate(mask);
            interpolate(gain);
            interpolate(floor);
            for (let i = 0; i < hop; i++) {
                let currentGain = speechGain(xi[i], nu[i]);
                if (gain[i] < currentGain * 0.333) currentGain = gain[i] * 3;
                enhanced[i] = 0.2 * enhanced[i] + 0.8 * currentGain * currentGain * power[i];
                currentGain = Math.max(currentGain, floor[i]);
                gain[i] = currentGain;
                const mixed = (1 - mask[i]) * Math.sqrt(floor[i]) + mask[i] * Math.sqrt(currentGain);
                mask[i] = mixed * mixed;
                real[i] *= mask[i];
                if (i > 0) {
                    imag[i] *= mask[i];
                    real[size - i] *= mask[i];
                    imag[size - i] *= mask[i];
                }
            }
            real[hop] *= mask[0];
            fft(real, imag, true);
            for (let i = 0; i < hop; i++) {
                output[offset + i] = (tail[i] + real[i] * window[i]) * outputGain / 32768;
                tail[i] = real[i + hop] * window[i + hop];
            }
        }
        return { process: process };
    }

    function createScriptProcessor(ctx, options) {
        const processor = ctx.createScriptProcessor(4096, 1, 1);
        processor.isCustomFilter = true;
        let state = createNoiseReductionState(ctx.sampleRate, options.performFFT), wasEnabled = false;
        processor.resetSpectralState = function () { state = createNoiseReductionState(ctx.sampleRate, options.performFFT); };
        processor.onaudioprocess = function (event) {
            const input = event.inputBuffer.getChannelData(0), output = event.outputBuffer.getChannelData(0);
            const settings = options.getSettings() || {}, enabled = !!settings.enabled;
            if (enabled && !wasEnabled) processor.resetSpectralState();
            wasEnabled = enabled;
            if (!enabled) { output.set(input); return; }
            const level = settings.level === undefined ? 15 : settings.level;
            const outputGain = Math.pow(10, (settings.gain || 0) / 20);
            for (let offset = 0; offset < input.length; offset += 512) state.process(input, offset, output, level, outputGain);
        };
        return processor;
    }

    function processNoiseReductionBlock(processor, block, workletFft, sampleRate) {
        if (!processor.nrState) processor.nrState = createNoiseReductionState(sampleRate, workletFft);
        const settings = processor.settings;
        const level = settings.level === undefined ? 15 : settings.level;
        const outputGain = Math.pow(10, (settings.gain || 0) / 20);
        for (let offset = 0; offset < block.length; offset += 512) {
            processor.nrState.process(block, offset, processor.nrReady.subarray(processor.nrReadyLength), level, outputGain);
        }
        processor.nrReadyLength += block.length;
    }

    root.AudioFilterModules = root.AudioFilterModules || {};
    root.AudioFilterModules.noiseReduction = {
        createScriptProcessor: createScriptProcessor,
        workletSource: createNoiseReductionState.toString() + '\n' + processNoiseReductionBlock.toString()
    };
})(window);
