import assert from 'node:assert/strict'
import { test, afterEach } from 'node:test'
import { requestJson } from './api.js'

const originalFetch = globalThis.fetch
afterEach(() => { globalThis.fetch = originalFetch })

test('成功响应返回 JSON', async () => {
  globalThis.fetch = async () => new Response('{"status":"ok"}')
  assert.deepEqual(await requestJson('/api/health'), { status: 'ok' })
})

test('网络错误给出可读提示', async () => {
  globalThis.fetch = async () => { throw new Error('network') }
  await assert.rejects(requestJson('/api/health'), /无法连接本地接口/)
})

test('HTTP 失败不暴露服务端响应内容', async () => {
  globalThis.fetch = async () => new Response('secret', { status: 500 })
  await assert.rejects(requestJson('/api/health'), (error) =>
    error.message.includes('HTTP 500') && !error.message.includes('secret'))
})

test('无效 JSON 不当作成功', async () => {
  globalThis.fetch = async () => new Response('not json')
  await assert.rejects(requestJson('/api/health'), /数据格式无效/)
})
