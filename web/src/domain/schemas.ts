import { z } from "zod";

export const AppSettingsSchema = z.object({
  theme: z.enum(["dark", "light", "system"]),
  minSimilarity: z.number().min(0.001).max(0.95),
  minMargin: z.number().min(0).max(0.5),
  preferWebGPU: z.boolean(),
  autoRunDetr: z.boolean(),
});

export const CustomDomainSchema = z.object({
  key: z.string().min(1).regex(/^[a-z0-9_]+$/),
  label: z.string().min(1).max(60),
  description: z.string().max(240),
  prompts: z.array(z.string().min(1)).min(1),
  classes: z.array(z.string().min(1)).min(2),
  isCustom: z.literal(true),
  experimental: z.literal(true),
});

const BaselineRowSchema = z.object({
  accuracy: z.number().min(0).max(1),
  ci95: z.tuple([z.number().min(0).max(1), z.number().min(0).max(1)]),
  n_train: z.number().int().nonnegative(),
  n_test: z.number().int().nonnegative(),
});

export const ShortcutBaselinesSchema = z.object({
  schema_version: z.string(),
  generated_at: z.string(),
  manifest_sha256: z.string().min(16),
  seed: z.number().int(),
  source: z.string(),
  domains: z.record(
    z.string(),
    z.object({
      num_classes: z.number().int().positive(),
      chance_accuracy: z.number().min(0).max(1),
      metadata_only: BaselineRowSchema,
      image_size_only: BaselineRowSchema,
      mean_rgb_only: BaselineRowSchema,
      leave_one_country_out_majority: z
        .record(
          z.string(),
          z.object({
            majority_pred: z.string(),
            accuracy: z.number().min(0).max(1),
            n_test: z.number().int().nonnegative(),
          })
        )
        .optional(),
    })
  ),
});

export type ShortcutBaselines = z.infer<typeof ShortcutBaselinesSchema>;

export const EvaluationBundleSchema = z.object({
  schema_version: z.string(),
  generated_at: z.string(),
  source: z.string(),
  categories: z.record(
    z.string(),
    z.object({
      metrics: z.object({
        category: z.string(),
        evaluated_at: z.string(),
        num_samples: z.number().int().nonnegative(),
        class_names: z.array(z.string()),
        accuracy: z.number().min(0).max(1),
        macro_precision: z.number().min(0).max(1),
        macro_recall: z.number().min(0).max(1),
        macro_f1: z.number().min(0).max(1),
        weighted_f1: z.number().min(0).max(1),
        ece: z.number().min(0).max(1),
        reliability_bins: z.array(
          z.object({
            bin_start: z.number(),
            bin_end: z.number(),
            count: z.number().int().nonnegative(),
            avg_confidence: z.number(),
            accuracy: z.number(),
          })
        ),
        per_class: z.array(
          z.object({
            class_name: z.string(),
            precision: z.number(),
            recall: z.number(),
            f1: z.number(),
            support: z.number().int().nonnegative(),
          })
        ),
        confusion_matrix: z.array(z.array(z.number().int().nonnegative())),
      }),
      training_history: z
        .object({
          epochs: z.array(z.number()),
          fine_tune_start_epoch: z.number().nullable(),
          metrics: z.record(z.string(), z.array(z.number())),
        })
        .nullable()
        .optional(),
    })
  ),
});

export const ModelBundleMetadataSchema = z.object({
  domain: z.string().min(1),
  model_name: z.string().min(1),
  onnx_filename: z.string().endsWith(".onnx"),
  labels: z.array(z.string().min(1)).min(2),
  input_size: z.tuple([z.number().int().positive(), z.number().int().positive()]),
  resize_mode: z.enum(["stretch", "pad"]),
  normalization: z.object({
    mean: z.tuple([z.number(), z.number(), z.number()]),
    std: z.tuple([z.number(), z.number(), z.number()]),
  }),
  temperature: z.number().positive(),
  min_calibrated_prob: z.number().min(0).max(1),
  max_ood_distance: z.number().positive(),
  dataset_manifest_sha256: z.string().min(16),
  licence: z.string().min(1),
  outputs: z.array(z.string()).min(1),
  metrics_file: z.string(),
});
