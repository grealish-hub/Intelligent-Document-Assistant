<script setup>
import { onMounted, ref, watch } from 'vue'
import { requestJson } from './api'

const collection = defineModel('collection', { type: String, required: true })
const collections = ref([])
const documents = ref([])
const upload = ref(null)
const splitMode = ref('plain_text')
const selected = ref('')
const perception = ref(null)
const message = ref('')
const busy = ref(false)
const deleteTarget = ref(null)

async function run(action) {
  busy.value = true
  message.value = ''
  try { await action() } catch (error) { message.value = error.message } finally { busy.value = false }
}
async function refreshCollections() {
  collections.value = (await requestJson('/api/documents/collections')).collections
}
async function refreshCatalog() {
  documents.value = (await requestJson(`/api/documents/catalog?collection=${encodeURIComponent(collection.value)}`)).documents
  selected.value = ''
  perception.value = null
  deleteTarget.value = null
}
function changeCollection() { documents.value = []; selected.value = ''; perception.value = null; deleteTarget.value = null }
watch(collection, changeCollection)
function analyze(event) {
  upload.value = null
  const file = event.target.files[0]
  if (!file) return
  run(async () => {
    const body = new FormData()
    body.append('file', file)
    upload.value = await requestJson('/api/documents/uploads', { method: 'POST', body })
    splitMode.value = upload.value.analysis.recommended_mode
  })
}
function indexDocument() {
  run(async () => {
    const result = await requestJson('/api/documents/index', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ upload_id: upload.value.upload_id, collection: collection.value, split_mode: splitMode.value }) })
    upload.value = null
    message.value = `索引完成：${result.source_file}，共 ${result.indexed_count} 个文本块。${result.memory_warning || ''}`
    try { await refreshCatalog() } catch { message.value += ' 文档目录刷新失败，请手动刷新。' }
  })
}
function showPerception() {
  run(async () => { perception.value = (await requestJson(`/api/documents/perception/${encodeURIComponent(selected.value)}`)).perception; if (!perception.value) message.value = '尚未找到该文档的感知记录。' })
}
function deleteDocument() {
  const document = documents.value.find(item => item.document_id === selected.value)
  if (!document) return
  deleteTarget.value = { ...document, collection: collection.value }
}
function confirmDelete() {
  const target = deleteTarget.value
  if (!target || target.collection !== collection.value || target.document_id !== selected.value) return
  run(async () => {
    const result = await requestJson(`/api/documents/${encodeURIComponent(target.document_id)}?collection=${encodeURIComponent(target.collection)}`, { method: 'DELETE' })
    deleteTarget.value = null
    message.value = `已删除 ${result.chunk_count} 个文本块。${result.cleanup_warning || ''}`
    try { await refreshCatalog() } catch { message.value += ' 文档目录刷新失败，请手动刷新。' }
  })
}
onMounted(() => run(refreshCollections))
</script>

<template>
  <div class="library">
    <section class="panel">
      <h2>文档集合</h2>
      <div class="row"><label>集合名称<input v-model="collection" list="collections" @input="changeCollection" /></label><datalist id="collections"><option v-for="name in collections" :key="name" :value="name" /></datalist><button :disabled="busy" @click="run(refreshCollections)">刷新集合</button><button :disabled="busy || !collection.trim()" @click="run(refreshCatalog)">刷新文档</button></div>
    </section>
    <section class="panel">
      <h2>上传 Markdown</h2><p>先分析文档结构，再选择切分方式并建立索引。</p>
      <label>选择文件<input type="file" accept=".md" :disabled="busy" @change="analyze" /></label>
      <div v-if="upload" class="analysis"><strong>{{ upload.filename }}</strong><p>有效标题：{{ upload.analysis.heading_count }} 个；含正文的章节：{{ upload.analysis.non_empty_section_count }} 个</p><p>标题级别：{{ upload.analysis.heading_levels.map(level => `H${level}`).join('、') || '未检测到' }}</p><p>{{ upload.analysis.recommendation_reason }}</p><label>切分模式<select v-model="splitMode"><option value="markdown_headings">按 Markdown 标题切分</option><option value="plain_text">按纯文本切分</option></select></label><button class="primary" :disabled="busy || !collection.trim()" @click="indexDocument">建立索引</button></div>
    </section>
    <section class="panel">
      <h2>集合中的文档</h2><p v-if="!documents.length">暂无已加载的文档，请刷新目录。</p>
      <label v-if="documents.length">选择文档<select v-model="selected" @change="perception = null; deleteTarget = null"><option value="">请选择</option><option v-for="doc in documents" :key="doc.document_id" :value="doc.document_id">{{ doc.source_file }} · {{ doc.chunk_count }} 块 · {{ doc.document_id }}</option></select></label>
      <div class="row"><button :disabled="busy || !selected" @click="showPerception">查看文档感知</button><button :disabled="busy || !selected" @click="deleteDocument">删除所选文档</button></div>
      <div v-if="deleteTarget" class="analysis" role="alert"><p>确定从集合「{{ deleteTarget.collection }}」删除「{{ deleteTarget.source_file }}」的索引吗？</p><div class="row"><button :disabled="busy" @click="confirmDelete">确认删除</button><button :disabled="busy" @click="deleteTarget = null">取消</button></div></div>
      <div v-if="perception" class="analysis"><strong>文档感知</strong><p>文件：{{ perception.source_file }} · {{ perception.file_size_bytes }} 字节</p><p>切分模式：{{ perception.structure_mode }} · 表格：{{ perception.table_count }} · 图片：{{ perception.image_count }}</p></div>
    </section>
    <p v-if="busy" role="status">正在处理，请稍候…</p><p v-else-if="message" role="status">{{ message }}</p>
  </div>
</template>
