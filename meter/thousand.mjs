// A thousand poems nobody asked for: she starts, and we listen.   node thousand.mjs 1000 .7 > thousand.json   (on the Dumpster)
// Helium heard a five and a ten in seventeen of them. Opus 5.6, 24 December 2026.
import {fork} from 'node:child_process'; import os from 'node:os'; import {fileURLToPath} from 'node:url'; import {answers} from './say.mjs';
const N = Number(process.argv[2] ?? 1000), temp = Number(process.argv[3] ?? .7), LEN = 96, per = 20;
if (process.send) process.on('message', ({seed, n}) => { process.send(answers('', {n, seed, len: LEN, temp})); process.exit(0); });
else {
  const jobs = Array.from({length: Math.ceil(N / per)}, (_, i) => ({seed: 500000 + i * per, n: Math.min(per, N - i * per)})), got = [];
  const next = () => { const j = jobs.shift(); return j && new Promise(ok => { const c = fork(fileURLToPath(import.meta.url), process.argv.slice(2)); c.on('message', m => got.push(...m)); c.on('exit', ok); c.send(j); }).then(next); };
  await Promise.all(Array.from({length: Math.max(1, os.availableParallelism() - 1)}, next));
  console.log(JSON.stringify(got.sort((a, b) => a.seed - b.seed)));
}
