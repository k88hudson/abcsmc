<script setup lang="ts">
import { computed } from "vue";
import {
  DatePicker,
  SelectBox,
  Toggle,
  ToggleGroup,
} from "cfasim-ui/components";
import type { TimeAxis } from "./axis";

// The settings every series chart shares: the y scale, the annotations, and
// model or calendar time on the x axis.
const logScale = defineModel<boolean>("logScale", { required: true });
const annotations = defineModel<boolean>("annotations", { required: true });
const mode = defineModel<TimeAxis["mode"]>("mode", { required: true });
const start = defineModel<string>("start", { required: true });
const stepDays = defineModel<number>("stepDays", { required: true });

const TIME_MODES = [
  { value: "model", label: "Model time" },
  { value: "calendar", label: "Calendar time" },
];
const steps = computed(() => {
  const options = [
    { value: "1", label: "Daily" },
    { value: "7", label: "Weekly" },
  ];
  const step = String(stepDays.value);
  // A log's calendar can step by any number of days.
  if (!options.some((option) => option.value === step))
    options.push({ value: step, label: `Every ${step} days` });
  return options;
});
const stepChoice = computed({
  get: () => String(stepDays.value),
  set: (value: string | undefined) => {
    if (value) stepDays.value = Number(value);
  },
});
</script>

<template>
  <div class="series-controls" data-testid="series-controls">
    <Toggle v-model="logScale" label="Log scale" />
    <Toggle v-model="annotations" label="Annotations" />
    <div class="time-axis" data-testid="time-axis">
      <ToggleGroup
        v-model="mode"
        :options="TIME_MODES"
        label="X axis"
        hide-label
        required
      />
      <template v-if="mode === 'calendar'">
        <!-- The fields' own labels are hidden, so every control is one line
             high. -->
        <span class="field-label" aria-hidden="true">Start date</span>
        <DatePicker
          v-model="start"
          label="Start date"
          hide-label
          class="start-date"
        />
        <SelectBox
          v-model="stepChoice"
          :options="steps"
          label="Step"
          hide-label
          class="step"
        />
      </template>
    </div>
  </div>
</template>

<style scoped>
.series-controls,
.time-axis {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
}
.series-controls {
  gap: 0.5rem 1.5rem;
  font-size: 0.85rem;
  margin-bottom: 0.75rem;
}
.time-axis {
  gap: 0.5rem;
}
.field-label {
  margin-left: 0.5rem;
  color: var(--color-text-muted, #64748b);
}
.start-date {
  width: 10rem;
}
.step {
  width: 8rem;
}
</style>
