(function (root) {
    'use strict';

    async function processHop(dtln, hop, dependencies) {
        const blockSize = dependencies.blockSize;
        const hopSize = dependencies.hopSize;
        const real = dependencies.real;
        const imag = dependencies.imag;
        const magnitude = dependencies.magnitude;
        const phase = dependencies.phase;
        const fft = dependencies.fft;
        const ort = dependencies.ort;
        const inputBoost = dtln.inputBoost || 1;

        dtln.winBuf.copyWithin(0, hopSize, blockSize);
        for (let i = 0; i < hopSize; i++) dtln.winBuf[blockSize - hopSize + i] = hop[i] * inputBoost;

        real.set(dtln.winBuf);
        imag.fill(0);
        fft(real, imag, false);
        for (let k = 0; k <= blockSize / 2; k++) {
            magnitude[k] = Math.sqrt(real[k] * real[k] + imag[k] * imag[k]);
            phase[k] = Math.atan2(imag[k], real[k]);
        }

        const result1 = await dtln.session1.run({
            input_2: new ort.Tensor('float32', magnitude, [1, 1, blockSize / 2 + 1]),
            input_3: new ort.Tensor('float32', dtln.state1, [1, 2, 128, 2])
        });
        const mask = result1.activation_2.data;
        dtln.state1 = Float32Array.from(result1.tf_op_layer_stack_2.data);

        for (let k = 0; k <= blockSize / 2; k++) {
            const maskedMagnitude = magnitude[k] * Math.max(mask[k], dtln.maskFloor);
            real[k] = maskedMagnitude * Math.cos(phase[k]);
            imag[k] = maskedMagnitude * Math.sin(phase[k]);
            if (k > 0 && k < blockSize / 2) {
                real[blockSize - k] = real[k];
                imag[blockSize - k] = -imag[k];
            }
        }
        fft(real, imag, true);

        const result2 = await dtln.session2.run({
            input_4: new ort.Tensor('float32', real.slice(0, blockSize), [1, 1, blockSize]),
            input_5: new ort.Tensor('float32', dtln.state2, [1, 2, 128, 2])
        });
        const outputBlock = result2.conv1d_3.data;
        dtln.state2 = Float32Array.from(result2.tf_op_layer_stack_5.data);

        dtln.outBuf.copyWithin(0, hopSize, blockSize);
        dtln.outBuf.fill(0, blockSize - hopSize);
        for (let i = 0; i < blockSize; i++) dtln.outBuf[i] += outputBlock[i] / inputBoost;

        const delayedDry = dtln.dryDelay.splice(0, hopSize);
        for (let i = 0; i < hopSize; i++) dtln.dryDelay.push(hop[i]);
        for (let i = 0; i < hopSize; i++) {
            dtln.pendingOut.push(dtln.outBuf[i] * dtln.wetMix + delayedDry[i] * (1 - dtln.wetMix));
        }
    }

    function createFft(size) {
        const bitReversed = new Uint16Array(size);
        const cos = new Float32Array(size / 2);
        const sin = new Float32Array(size / 2);
        const bits = Math.log2(size);
        for (let i = 0; i < size; i++) {
            let j = 0, k = i;
            for (let l = 0; l < bits; l++) { j = (j << 1) | (k & 1); k >>= 1; }
            bitReversed[i] = j;
        }
        for (let i = 0; i < size / 2; i++) {
            const theta = -2 * Math.PI * i / size;
            cos[i] = Math.cos(theta);
            sin[i] = Math.sin(theta);
        }
        return function (real, imag, inverse) {
            for (let i = 0; i < size; i++) {
                const j = bitReversed[i];
                if (i < j) {
                    const tr = real[i]; real[i] = real[j]; real[j] = tr;
                    const ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
                }
            }
            for (let halfSize = 1; halfSize < size; halfSize <<= 1) {
                const step = size / (2 * halfSize);
                for (let i = 0; i < size; i += 2 * halfSize) {
                    for (let k = 0, tIdx = 0; k < halfSize; k++, tIdx += step) {
                        const tCos = cos[tIdx];
                        const tSin = inverse ? -sin[tIdx] : sin[tIdx];
                        const j = i + k + halfSize;
                        const tr = tCos * real[j] - tSin * imag[j];
                        const ti = tCos * imag[j] + tSin * real[j];
                        real[j] = real[i + k] - tr;
                        imag[j] = imag[i + k] - ti;
                        real[i + k] += tr;
                        imag[i + k] += ti;
                    }
                }
            }
            if (inverse) {
                for (let i = 0; i < size; i++) { real[i] /= size; imag[i] /= size; }
            }
        };
    }

    async function loadDtlnEngine(scope, basePath, config) {
        scope.importScripts(basePath + 'ort/ort.min.js');
        const ort = scope.ort;
        ort.env.wasm.wasmPaths = basePath + 'ort/';
        ort.env.wasm.numThreads = 1;
        const options = { executionProviders: ['wasm'] };
        const session1 = await ort.InferenceSession.create(basePath + 'model_1.onnx', options);
        const session2 = await ort.InferenceSession.create(basePath + 'model_2.onnx', options);
        const dependencies = {
            blockSize: config.blockSize,
            hopSize: config.hopSize,
            real: new Float32Array(config.blockSize),
            imag: new Float32Array(config.blockSize),
            magnitude: new Float32Array(config.blockSize / 2 + 1),
            phase: new Float32Array(config.blockSize / 2 + 1),
            fft: createFft(config.blockSize),
            ort: ort
        };
        return {
            createState: function () {
                return {
                    session1: session1,
                    session2: session2,
                    state1: new Float32Array(config.stateLength),
                    state2: new Float32Array(config.stateLength),
                    winBuf: new Float32Array(config.blockSize),
                    outBuf: new Float32Array(config.blockSize),
                    dryDelay: new Array(config.blockSize - config.hopSize).fill(0)
                };
            },
            process: function (state, hop) { return processHop(state, hop, dependencies); }
        };
    }

    // Serialized into the worker: must not reference anything outside its parameters.
    function runWorker(scope, createResampler, loadEngine) {
        let config = null;
        let engine = null;
        let settings = {};
        let ctxRate = 48000;
        let state = null;
        let queue = [];
        let queued = 0;
        let replyTo = scope;
        let scheduled = false;
        let running = false;
        let overrunReported = false;

        function reset() {
            queue = [];
            queued = 0;
            state = Object.assign(engine.createState(), {
                pending: [],
                pendingOut: [],
                presenceState: 0,
                resampleIn: createResampler(ctxRate / config.rate),
                resampleOut: createResampler(config.rate / ctxRate)
            }, settings);
        }

        function schedule() {
            if (scheduled || running || !engine) return;
            scheduled = true;
            // A macrotask lets all waiting input arrive (and stale input get dropped) first.
            scope.setTimeout(pump, 0);
        }

        function enqueue(samples, source) {
            if (!engine) return;
            replyTo = source;
            queue.push(samples);
            queued += samples.length;
            let excess = queued - Math.ceil(ctxRate * config.maxQueueSeconds);
            if (excess > 0 && !overrunReported) {
                scope.postMessage({ type: 'overrun' });
                overrunReported = true;
            }
            while (excess > 0) {
                const drop = Math.min(excess, queue[0].length);
                if (drop === queue[0].length) queue.shift();
                else queue[0] = queue[0].subarray(drop);
                queued -= drop;
                excess -= drop;
            }
            schedule();
        }

        function send(current) {
            const resampled = current.resampleOut(current.pendingOut);
            current.pendingOut = [];
            if (!resampled.length) return;
            const gain = Math.pow(10, current.gainDb / 20);
            const samples = new Float32Array(resampled.length);
            for (let i = 0; i < resampled.length; i++) {
                const sample = resampled[i];
                samples[i] = (sample + current.presence * (sample - current.presenceState)) * gain;
                current.presenceState = sample;
            }
            replyTo.postMessage({ type: 'output', samples: samples }, [samples.buffer]);
        }

        async function pump() {
            scheduled = false;
            running = true;
            const current = state;
            try {
                for (const chunk of queue) {
                    const resampled = current.resampleIn(chunk);
                    for (let i = 0; i < resampled.length; i++) current.pending.push(resampled[i]);
                }
                queue = [];
                queued = 0;
                overrunReported = false;
                // A reset replaces the state object, which discards work still in flight.
                while (current === state && current.pending.length >= config.hopSize) {
                    await engine.process(current, current.pending.splice(0, config.hopSize));
                    if (current === state) send(current);
                }
            } catch (error) {
                scope.postMessage({ type: 'processing-error', message: (error && error.message) || String(error) });
            }
            running = false;
            if (queue.length) schedule();
        }

        async function init(data) {
            config = data.config;
            engine = await loadEngine(scope, data.basePath, config);
            reset();
        }

        function handle(data, source) {
            if (data.type === 'input') enqueue(data.samples, source);
            else if (data.type === 'connect') data.port.onmessage = function (event) { handle(event.data, data.port); };
            else if (data.type === 'settings') {
                settings = data.value;
                if (state) Object.assign(state, settings);
            } else if (data.type === 'reset') {
                ctxRate = data.ctxRate;
                settings = data.value;
                if (engine) reset();
            } else if (data.type === 'init') {
                init(data).then(function () {
                    scope.postMessage({ type: 'ready' });
                }, function (error) {
                    scope.postMessage({ type: 'init-error', message: (error && error.message) || String(error) });
                });
            }
        }

        scope.onmessage = function (event) { handle(event.data, scope); };
    }

    function createWorkerController(options) {
        const source = `'use strict';
            ${options.engine.functions.map(String).join('\n')}
            (${runWorker.toString()})(self, (${options.createResamplerFactory.toString()})(),
                ${options.engine.load.toString()});`;
        let worker = null;
        let loading = null;

        function post(message, transfer) {
            if (worker) worker.postMessage(message, transfer || []);
        }

        function load(basePath, config) {
            if (loading) return loading;
            loading = new Promise(function (resolve, reject) {
                let ready = false;
                function fail(message) {
                    worker.terminate();
                    worker = null;
                    loading = null;
                    if (ready) options.onFailure(new Error(message));
                    else reject(new Error(message));
                }
                const url = URL.createObjectURL(new Blob([source], { type: 'application/javascript' }));
                worker = new Worker(url);
                URL.revokeObjectURL(url);
                worker.onmessage = function (event) {
                    const data = event.data;
                    if (data.type === 'output') options.onOutput(data.samples);
                    else if (data.type === 'overrun') options.onOverrun();
                    else if (data.type === 'processing-error') console.error('[audio_filter] AI processing error:', data.message);
                    else if (data.type === 'init-error') fail(data.message);
                    else if (data.type === 'ready') {
                        ready = true;
                        resolve();
                    }
                };
                worker.onerror = function (event) { fail(event.message || 'AI worker error'); };
                post({ type: 'init', basePath: basePath, config: config });
            });
            return loading;
        }

        return {
            load: load,
            reset: function (ctxRate, value) { post({ type: 'reset', ctxRate: ctxRate, value: value }); },
            settings: function (value) { post({ type: 'settings', value: value }); },
            input: function (samples) { post({ type: 'input', samples: samples }, [samples.buffer]); },
            connect: function (port) { post({ type: 'connect', port: port }, [port]); }
        };
    }

    root.AudioFilterModules = root.AudioFilterModules || {};
    root.AudioFilterModules.dtln = {
        createWorkerController: createWorkerController,
        engine: { functions: [createFft, processHop], load: loadDtlnEngine }
    };
})(window);
