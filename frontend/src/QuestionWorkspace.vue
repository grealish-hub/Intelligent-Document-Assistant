<script setup>
import { ref } from 'vue'
import { requestJson } from './api'
import { sessionId, existingSessionId, forgetSession } from './session'

const collection = defineModel('collection', { type: String, required: true })
const mode = ref('vector')
const semantic = ref(false)
const consolidated = ref(false)
const question = ref('')
const answer = ref(null)
const message = ref('')
const busy = ref(false)
function clearDisplay() { answer.value = null; question.value = ''; message.value = '归档完成，当前对话已清空。' }
defineExpose({ clearDisplay })
async function ask() {
  if (!question.value.trim() || !collection.value.trim()) { message.value = '请输入集合名称和问题。'; return }
  busy.value = true; message.value = ''; answer.value = null
  try {
    const id = await sessionId()
    answer.value = await requestJson('/api/questions/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: id, question: question.value, collection: collection.value, retriever_mode: mode.value, use_semantic_memory: semantic.value, use_consolidated_memory: consolidated.value }) })
    message.value = answer.value.episode_id == null ? '本轮未保存情景记忆。' : '本轮问答已保存。'
  } catch (error) { message.value = error.message; if (error.status === 404) forgetSession() } finally { busy.value = false }
}
async function clear() {
  busy.value = true; message.value = ''
  try {
    const id = existingSessionId()
    if (id) await requestJson(`/api/questions/sessions/${encodeURIComponent(id)}/clear`, { method: 'POST' })
    answer.value = null; question.value = ''; message.value = '已开始新对话，历史记录仍保留。'
  } catch (error) { if (error.status === 404) { forgetSession(); answer.value = null; question.value = ''; message.value = '旧会话已失效，已开始新对话。' } else message.value = error.message } finally { busy.value = false }
}
</script>

<template>
  <div class="library">
    <section class="panel">
      <h2>问答设置</h2>
      <div class="row"><label>集合名称<input v-model="collection" :disabled="busy" /></label><label>检索模式<select v-model="mode" :disabled="busy"><option value="vector">向量检索</option><option value="bm25">BM25 词法检索</option><option value="hybrid">向量 + BM25 融合</option></select></label></div>
      <div class="row"><label class="check"><input v-model="semantic" type="checkbox" :disabled="busy" />使用概念记忆辅助</label><label class="check"><input v-model="consolidated" type="checkbox" :disabled="busy" />使用已保存整合记忆辅助</label></div>
      <p>记忆仅辅助理解学习背景，回答和引用仍以文档资料为依据。</p>
    </section>
    <section class="panel"><h2>向文档提问</h2><label>问题<textarea v-model="question" rows="4" :disabled="busy" placeholder="输入你想了解的问题"></textarea></label><div class="row"><button class="primary" :disabled="busy" @click="ask">提交问题</button><button :disabled="busy" @click="clear">新对话</button></div></section>
    <section v-if="answer" class="panel"><h2>回答</h2><p class="answer-text">{{ answer.answer }}</p><h3>引用资料</h3><ul v-if="answer.citations.length"><li v-for="(citation, index) in answer.citations" :key="index">{{ citation.source_file }} · {{ citation.section_path }} · 块 {{ citation.chunk_index }}</li></ul><p v-else>暂无引用。</p></section>
    <p role="status">{{ busy ? '正在处理，请稍候…' : message }}</p>
  </div>
</template>
