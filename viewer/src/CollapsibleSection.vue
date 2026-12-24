<script setup lang="ts">
import { useId } from "vue";

defineProps<{
  title: string;
  subtitle?: string;
}>();

const open = defineModel<boolean>("open", { default: true });
const bodyId = useId();
</script>

<template>
  <section>
    <h2>
      <button
        type="button"
        class="toggle"
        :aria-expanded="open"
        :aria-controls="bodyId"
        @click="open = !open"
      >
        <svg class="caret" viewBox="0 0 12 12" aria-hidden="true">
          <path d="M4 2l4 4-4 4" />
        </svg>
        {{ title }}
      </button>
      <small v-if="subtitle">{{ subtitle }}</small>
    </h2>
    <!-- A collapsed body stays laid out at full width, like a tab that is
         not showing, so its charts keep their size and exports include
         them. -->
    <div :id="bodyId" class="body" :class="{ parked: !open }" :inert="!open">
      <slot />
    </div>
  </section>
</template>

<style scoped>
.toggle {
  display: inline-flex;
  align-items: center;
  gap: 0.35em;
  padding: 0;
  border: 0;
  background: none;
  font: inherit;
  color: inherit;
  cursor: pointer;
}
.toggle:focus-visible {
  outline: 2px solid var(--color-primary, #0057b7);
  outline-offset: 2px;
  border-radius: 2px;
}
.caret {
  width: 0.6em;
  height: 0.6em;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.75;
  stroke-linecap: round;
  stroke-linejoin: round;
  transition: transform 0.15s;
}
.toggle[aria-expanded="true"] .caret {
  transform: rotate(90deg);
}
h2 small {
  font-weight: normal;
  color: var(--color-text-muted, #64748b);
  font-size: 0.8em;
  margin-left: 0.5em;
}
.body.parked {
  height: 0;
  overflow: hidden;
  visibility: hidden;
}
</style>
