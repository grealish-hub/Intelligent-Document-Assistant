<script setup>
import { onMounted, ref } from 'vue'
import { requestJson } from './api'
import MemoryManagement from './MemoryManagement.vue'

const emit = defineEmits(['archived'])

const data = ref(null)
const notes = ref({ content: '', document_id: '' })
const concept = ref({ name: '', summary: '', user_understanding: '' })
const review = ref(null)
const busy = ref(false)
const message = ref('')

async function load() { data.value = await requestJson('/api/learning/overview') }
async function run(action) {
  busy.value = true; message.value = ''
  try { await action() } catch (error) { message.value = error.message } finally { busy.value = false }
}
function saveNote() {
  if (!notes.value.content.trim()) { message.value = '请输入笔记内容。'; return }
  run(async () => {
    await requestJson('/api/learning/notes', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(notes.value) })
    notes.value = { content: '', document_id: '' }; message.value = '笔记已保存。'
    try { await load() } catch { message.value += ' 刷新失败，请手动刷新。' }
  })
}
function saveConcept() {
  if (!Object.values(concept.value).every(value => value.trim())) { message.value = '请填写概念名称、总结和理解。'; return }
  run(async () => {
    await requestJson('/api/learning/concepts', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(concept.value) })
    concept.value = { name: '', summary: '', user_understanding: '' }; message.value = '概念已保存。'
    try { await load() } catch { message.value += ' 刷新失败，请手动刷新。' }
  })
}
onMounted(() => run(load))
</script>

<template>
  <div class="library">
    <section class="panel"><div class="row"><h2>学习进度</h2><button :disabled="busy" @click="run(load)">刷新进度</button><a class="action-link" href="/api/learning/report" download>导出 JSON 报告</a></div>
      <div v-if="data"><p>文档 {{ data.progress.document_count }} · 问答 {{ data.progress.question_count }} · 笔记 {{ data.progress.note_count }} · 概念 {{ data.progress.concept_count }}</p><h3>学习建议</h3><div v-for="item in data.suggestions" :key="item.title"><strong>{{ item.title }}</strong><p>{{ item.reason }} {{ item.next_action }}</p></div></div>
    </section>
    <section class="panel"><h2>记录笔记</h2><label>笔记内容<textarea v-model="notes.content" rows="3" /></label><label>关联文档 ID（可选）<input v-model="notes.document_id" /></label><button class="primary" :disabled="busy" @click="saveNote">保存笔记</button></section>
    <section class="panel"><h2>沉淀概念</h2><label>概念名称<input v-model="concept.name" /></label><label>客观总结<textarea v-model="concept.summary" rows="2" /></label><label>我的理解<textarea v-model="concept.user_understanding" rows="2" /></label><button class="primary" :disabled="busy" @click="saveConcept">保存概念</button><button :disabled="busy" @click="run(async () => { review = (await requestJson('/api/learning/review')).items })">生成复习清单</button><div v-if="review"><p v-if="!review.length">暂无概念，请先保存概念。</p><div v-for="item in review" :key="item.name" class="analysis"><strong>{{ item.name }}</strong><p>{{ item.self_test_question }}</p><details><summary>查看对照</summary><p>{{ item.summary }}</p><p>{{ item.user_understanding }}</p></details></div></div></section>
    <section v-if="data" class="panel"><h2>最近学习记录</h2><h3>笔记</h3><p v-if="!data.notes.length">暂无笔记。</p><p v-for="(item, i) in data.notes" :key="i">{{ item.content }} <span v-if="item.document_id">（关联：{{ item.document_id }}）</span></p><h3>概念</h3><p v-if="!data.concepts.length">暂无概念。</p><p v-for="(item, i) in data.concepts" :key="i">{{ item.name }}：{{ item.summary }}（我的理解：{{ item.user_understanding }}）</p><h3>近期问答</h3><p v-if="!data.episodes.length">暂无问答。</p><div v-for="(item, i) in data.episodes" :key="i" class="analysis"><strong>{{ item.question }}</strong><p class="answer-text">{{ item.answer }}</p><p v-for="(cite, j) in item.citations" :key="j">{{ cite.source_file }} · {{ cite.section_path }} · 块 {{ cite.chunk_index }}</p></div></section>
    <MemoryManagement @archived="emit('archived'); run(load)" @restored="run(load)" />
    <p role="status">{{ busy ? '正在处理，请稍候…' : message }}</p>
  </div>
</template>
