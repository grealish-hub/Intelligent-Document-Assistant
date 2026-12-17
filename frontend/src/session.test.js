import assert from 'node:assert/strict'
import { test } from 'node:test'

test('独立页面实例不复用会话，当前页面并发请求只创建一次', async () => {
  const original = globalThis.fetch
  let count = 0
  globalThis.fetch = async () => new Response(JSON.stringify({ session_id: `session-${++count}` }))
  try {
    const first = await import('./session.js?first-page')
    const second = await import('./session.js?second-page')
    const [a, b] = await Promise.all([first.sessionId(), first.sessionId()])
    assert.equal(a, b)
    assert.notEqual(a, await second.sessionId())
    first.forgetSession()
    assert.notEqual(a, await first.sessionId())
  } finally { globalThis.fetch = original }
})
