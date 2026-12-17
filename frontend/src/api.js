/** 统一处理本机 API 的网络、HTTP 和 JSON 错误。 */
export async function requestJson(path, options = {}) {
  let response
  try {
    response = await fetch(path, options)
  } catch {
    throw new Error('无法连接本地接口，请检查后端是否启动。')
  }

  if (!response.ok) {
    let detail
    try { detail = (await response.json()).detail } catch { /* 非 JSON 错误使用通用提示 */ }
    const allowedServerErrors = ['模型服务认证失败，请检查服务配置。']
    const safeDetail = typeof detail === 'string' && (response.status < 500 || allowedServerErrors.includes(detail))
    const error = new Error(safeDetail ? detail : `请求失败（HTTP ${response.status}），请稍后重试。`)
    error.status = response.status
    throw error
  }

  try {
    return await response.json()
  } catch {
    throw new Error('本地接口返回的数据格式无效。')
  }
}
