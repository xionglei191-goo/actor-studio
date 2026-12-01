import {
  executeTest,
  probeEnvironment,
  runBaselineDryRunChecks,
} from './e2e_common.mjs'
import { TIER1_WEB_TESTS } from './tier1_web.mjs'
import { TIER2_WEB_TESTS } from './tier2_web.mjs'
import { TIER3_WEB_TESTS } from './tier3_web.mjs'
import { TIER4_WEB_TESTS } from './tier4_web.mjs'

function parseArgs(argv) {
  const opts = {
    tier: 'all',
    mode: 'dry-run',
    baseUrl: 'http://127.0.0.1:8764',
    json: false,
  }
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === '--json') {
      opts.json = true
    } else if (arg === '--tier') {
      opts.tier = argv[++i]
    } else if (arg === '--mode') {
      opts.mode = argv[++i]
    } else if (arg === '--base-url') {
      opts.baseUrl = (argv[++i] || '').replace(/\/+$/, '')
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`)
    }
  }
  if (!['1', '2', '3', '4', 'all'].includes(opts.tier)) {
    throw new Error(`Invalid --tier "${opts.tier}" (expected 1|2|3|4|all)`)
  }
  if (!['dry-run', 'live'].includes(opts.mode)) {
    throw new Error(`Invalid --mode "${opts.mode}" (expected dry-run|live)`)
  }
  if (!opts.baseUrl || !/^https?:\/\//.test(opts.baseUrl)) {
    throw new Error(`Invalid --base-url "${opts.baseUrl}"`)
  }
  return opts
}

function selectTests(tier) {
  if (tier === '1') return TIER1_WEB_TESTS
  if (tier === '2') return TIER2_WEB_TESTS
  if (tier === '3') return TIER3_WEB_TESTS
  if (tier === '4') return TIER4_WEB_TESTS
  return [
    ...TIER1_WEB_TESTS,
    ...TIER2_WEB_TESTS,
    ...TIER3_WEB_TESTS,
    ...TIER4_WEB_TESTS,
  ]
}

function assertUniqueTestIds(tests) {
  const seen = new Set()
  for (const t of tests) {
    if (!t?.id) {
      throw new Error(`Test definition missing id: ${JSON.stringify(t)}`)
    }
    if (seen.has(t.id)) {
      throw new Error(`Duplicate test ID detected: ${t.id}`)
    }
    seen.add(t.id)
  }
}

async function main() {
  const opts = parseArgs(process.argv.slice(2))
  const tests = selectTests(opts.tier)
  assertUniqueTestIds(tests)

  const probe = await probeEnvironment(opts.baseUrl)
  if (!probe.metaOk) {
    throw new Error(`Target server unreachable at ${opts.baseUrl}/api/meta`)
  }

  if (opts.mode === 'dry-run') {
    await runBaselineDryRunChecks(opts.baseUrl)
  }

  const ctx = {
    mode: opts.mode,
    tier: opts.tier,
    baseUrl: opts.baseUrl,
    probe,
  }

  const results = []
  for (const t of tests) {
    results.push(await executeTest(t, ctx))
  }

  const payload = {
    runner: 'node',
    mode: opts.mode,
    tier: opts.tier,
    results,
  }

  const hasFail = results.some(r => r.status === 'fail')
  const hasPending = results.some(r => r.status === 'pending_milestone')
  const exitCode = (hasFail || (opts.mode === 'live' && hasPending)) ? 1 : 0

  if (opts.json) {
    process.stdout.write(JSON.stringify(payload, null, 2) + '\n', () => process.exit(exitCode))
  } else {
    for (const r of results) {
      console.log(`[${r.status.toUpperCase()}] ${r.id} (${r.feature}) - ${r.name} (${r.duration_ms}ms): ${r.detail}`)
    }
    const counts = results.reduce((acc, r) => {
      acc[r.status] = (acc[r.status] || 0) + 1
      return acc
    }, {})
    console.log(`Summary: total=${results.length}, ${JSON.stringify(counts)}`)
    process.exit(exitCode)
  }
}

main().catch(err => {
  console.error(String(err?.stack || err))
  process.exit(1)
})
