import { requestJson } from './api.js'

// 模块内变量属于当前页面实例；复制标签不会复制它。
let currentSession = null
let pendingSession = null
export async function sessionId() {
  if (currentSession) return currentSession
  if (!pendingSession) pendingSession = requestJson('/api/questions/sessions', { method: 'POST' })
  try { currentSession = (await pendingSession).session_id; return currentSession }
  finally { pendingSession = null }
}
export function existingSessionId() { return currentSession }
export function forgetSession() { currentSession = null }
