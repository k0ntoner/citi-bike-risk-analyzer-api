-- Run history lists the newest runs first (GET /runs).
CREATE INDEX idx_pipeline_run_created_at ON pipeline_run (created_at DESC);
