<script setup>
import { onMounted, ref } from 'vue'
import { requestJson } from './api'
import DocumentLibrary from './DocumentLibrary.vue'
import QuestionWorkspace from './QuestionWorkspace.vue'
import LearningCenter from './LearningCenter.vue'

const sections = [
  { id: 'documents', label: '文档库', description: '管理文档、查看结构并建立索引。' },
  { id: 'questions', label: '问答', description: '围绕文档提问，查看回答和引用。' },
  { id: 'learning', label: '学习中心', description: '记录学习成果，整理并回顾记忆。' },
]

const activeSection = ref(sections[0])
const collection = ref('ali_interview_markdown')
const questionWorkspace = ref(null)
const apiStatus = ref('正在连接本地接口…')

onMounted(async () => {
  try {
    const data = await requestJson('/api/health')
    if (data.status !== 'ok') throw new Error('接口响应异常')
    apiStatus.value = '本地接口已连接'
  } catch (error) {
    apiStatus.value = error.message
  }
})
</script>

<template>
  <div class="app-shell">
    <aside class="sidebar" aria-label="主导航">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">文</span>
        <div><strong>智能文档助手</strong><small>学习工作台</small></div>
      </div>
      <p class="nav-heading">工作空间</p>
      <nav>
        <button
          v-for="section in sections"
          :key="section.id"
          type="button"
          :class="{ active: activeSection.id === section.id }"
          :aria-current="activeSection.id === section.id ? 'page' : undefined"
          @click="activeSection = section"
        >{{ section.label }}</button>
      </nav>
    </aside>
    <main class="workspace">
      <header class="topbar"><span>工作空间 / {{ activeSection.label }}</span><span class="api-status" role="status">{{ apiStatus }}</span></header>
      <section class="content" aria-live="polite">
        <p class="eyebrow">DOCUMENT ASSISTANT</p>
        <h1>{{ activeSection.label }}</h1>
        <p class="description">{{ activeSection.description }}</p>
        <DocumentLibrary v-show="activeSection.id === 'documents'" v-model:collection="collection" />
        <QuestionWorkspace ref="questionWorkspace" v-show="activeSection.id === 'questions'" v-model:collection="collection" />
        <LearningCenter v-if="activeSection.id === 'learning'" @archived="questionWorkspace?.clearDisplay()" />
      </section>
    </main>
  </div>
</template>
