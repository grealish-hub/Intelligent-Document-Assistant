<script setup>
import { ref, watch } from 'vue'
import { requestJson } from './api'
import { sessionId } from './session'

const emit = defineEmits(['archived', 'restored'])
const cutoff = ref('')
const types = ref(['episode', 'concept', 'note'])
const preview = ref(null)
const draft = ref(null)
const saved = ref([])
const selected = ref('')
const sources = ref([])
const selectedIds = ref([])
const confirmed = ref(false)
const archived = ref([])
const restoreId = ref('')
const message = ref('')
const busy = ref(false)
const post = (path, body) => requestJson(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
async function run(action) { busy.value = true; message.value = ''; try { await action() } catch (error) { message.value = error.message } finally { busy.value = false } }
async function refreshSaved() { saved.value = (await requestJson('/api/learning/memories/consolidations')).items }
async function refreshArchived() { archived.value = (await requestJson('/api/learning/memories/archived')).items }
async function refreshSources() { sources.value = selected.value ? (await requestJson(`/api/learning/memories/consolidations/${selected.value}/sources`)).items : []; selectedIds.value = []; confirmed.value = false }
watch(selectedIds, () => { confirmed.value = false }, { deep: true })
function makeDraft() { run(async () => { draft.value = await post('/api/learning/memories/draft', { cutoff: cutoff.value }); message.value = '草稿尚未保存，请检查并编辑。' }) }
function saveDraft() { run(async () => { await post('/api/learning/memories/consolidations', { summary: draft.value.summary, source_episode_ids: draft.value.source_episode_ids }); draft.value = null; message.value = '摘要已保存，原问答保留。'; await refreshSaved() }) }
function archive() { run(async () => { await post('/api/learning/memories/archive', { session_id: await sessionId(), consolidation_id: Number(selected.value), episode_ids: selectedIds.value, confirmed: confirmed.value }); emit('archived'); message.value = '归档完成，当前对话已清空。'; await refreshSources(); await refreshArchived() }) }
function restore() { run(async () => { await post(`/api/learning/memories/archived/${restoreId.value}/restore`, {}); emit('restored'); message.value = '已恢复问答。'; restoreId.value = ''; await refreshArchived(); await refreshSources() }) }
</script>

<template>
  <section class="panel"><h2>记忆整理与归档</h2><p>查看旧记录并生成可编辑草稿；保存摘要后，可选择其来源问答进行可恢复归档。</p>
    <label>截止日期（UTC 日期或带时区时间）<input v-model="cutoff" placeholder="例如 2027-01-01" /></label>
    <div class="row"><label class="check"><input v-model="types" type="checkbox" value="episode" />问答</label><label class="check"><input v-model="types" type="checkbox" value="concept" />概念</label><label class="check"><input v-model="types" type="checkbox" value="note" />笔记</label></div>
    <div class="row"><button :disabled="busy" @click="run(async () => { preview = (await post('/api/learning/memories/preview', { cutoff, record_types: types })).records })">预览旧记忆</button><button :disabled="busy" @click="makeDraft">生成问答整合草稿</button></div>
    <div v-if="preview" class="analysis"><p v-if="!preview.length">没有符合条件的记录。</p><p v-for="item in preview" :key="item.record_type + item.record_id">{{ item.record_type }} #{{ item.record_id }} · {{ item.title }} · {{ item.preview }}</p></div>
    <div v-if="draft" class="analysis"><label>整合草稿（保存前请检查）<textarea v-model="draft.summary" rows="6" /></label><p>来源问答 ID：{{ draft.source_episode_ids.join('、') || '无' }}</p><button :disabled="busy || !draft.source_episode_ids.length" @click="saveDraft">确认保存摘要</button></div>
    <div class="row"><button :disabled="busy" @click="run(async () => { await refreshSaved(); await refreshArchived() })">刷新摘要和归档区</button></div>
    <label>选择已保存的摘要<select v-model="selected" @change="run(refreshSources)"><option value="">请选择</option><option v-for="item in saved" :key="item.consolidation_id" :value="String(item.consolidation_id)">#{{ item.consolidation_id }} · {{ item.summary }}</option></select></label>
    <div v-if="sources.length" class="analysis"><strong>来源问答</strong><div v-for="item in sources" :key="item.episode_id"><label class="check"><input v-model="selectedIds" type="checkbox" :value="item.episode_id" :disabled="!!item.archived_at" />#{{ item.episode_id }} {{ item.episode.question }}{{ item.archived_at ? '（已归档）' : '' }}</label><p>{{ item.episode.answer }}</p><p v-for="(citation, index) in item.episode.citations" :key="index">{{ citation.source_file }} · {{ citation.section_path }} · 块 {{ citation.chunk_index }}</p></div><label class="check"><input v-model="confirmed" type="checkbox" />我已核对并确认归档所选问答</label><button :disabled="busy || !selectedIds.length || !confirmed" @click="archive">归档所选问答</button></div>
    <label>恢复已归档问答<select v-model="restoreId"><option value="">请选择</option><option v-for="item in archived" :key="item.episode_id" :value="String(item.episode_id)">#{{ item.episode_id }} · {{ item.episode.question }}</option></select></label><button :disabled="busy || !restoreId" @click="restore">恢复所选问答</button>
    <p role="status">{{ busy ? '正在处理，请稍候…' : message }}</p>
  </section>
</template>
