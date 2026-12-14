CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS resource (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    reader_count BIGINT CHECK (reader_count IS NULL OR reader_count >= 0)
);

CREATE TABLE IF NOT EXISTS article_text (
    id UUID PRIMARY KEY,
    topic TEXT NOT NULL,
    text TEXT NOT NULL
);

ALTER TABLE article_text ADD COLUMN IF NOT EXISTS published_at TIMESTAMPTZ;
COMMENT ON COLUMN article_text.published_at IS 'Дата публикации статьи в источнике (UTC)';

CREATE INDEX IF NOT EXISTS article_text_published_at_idx
    ON article_text (published_at);

CREATE TABLE IF NOT EXISTS article_sources (
    article_id UUID PRIMARY KEY REFERENCES article_text(id) ON DELETE CASCADE,
    resource_id UUID NOT NULL REFERENCES resource(id) ON DELETE RESTRICT,
    source TEXT NOT NULL CHECK (source <> '')
);

CREATE INDEX IF NOT EXISTS article_sources_resource_idx
    ON article_sources (resource_id);

CREATE TABLE IF NOT EXISTS article_metrics (
    article_id UUID PRIMARY KEY REFERENCES article_text(id) ON DELETE CASCADE,
    views BIGINT CHECK (views IS NULL OR views >= 0),
    reactions BIGINT CHECK (reactions IS NULL OR reactions >= 0),
    comments BIGINT CHECK (comments IS NULL OR comments >= 0)
);

ALTER TABLE article_metrics
    ADD COLUMN IF NOT EXISTS popularity_pattern_score DOUBLE PRECISION
    CHECK (popularity_pattern_score BETWEEN -10 AND 10);

ALTER TABLE article_metrics ADD COLUMN IF NOT EXISTS audience BIGINT
    CHECK (audience IS NULL OR audience >= 0);
ALTER TABLE article_metrics ADD COLUMN IF NOT EXISTS collected_at TIMESTAMPTZ;
COMMENT ON COLUMN article_metrics.audience
    IS 'Аудитория источника на момент сбора этих метрик';
COMMENT ON COLUMN article_metrics.collected_at IS 'Время сбора социальных метрик (UTC)';

COMMENT ON COLUMN article_metrics.popularity_pattern_score
    IS 'оценка соответствия паттернам популярности';

CREATE TABLE IF NOT EXISTS article_vectors (
    article_id UUID PRIMARY KEY REFERENCES article_text(id) ON DELETE CASCADE,
    embedding vector NOT NULL,
    embedding_model TEXT
);

-- Legacy vectors have unknown provenance until they are recomputed.
ALTER TABLE article_vectors ADD COLUMN IF NOT EXISTS embedding_model TEXT;
-- Dimensions are validated against the configured embedding profile in Python.
-- This cast preserves legacy coordinates and allows explicit model migrations.
ALTER TABLE article_vectors ALTER COLUMN embedding TYPE vector;
COMMENT ON COLUMN article_vectors.embedding_model
    IS 'Модель, которой получен вектор; NULL означает неизвестное происхождение';

CREATE TABLE IF NOT EXISTS article_metric_snapshots (
    article_id UUID NOT NULL,
    resource_id UUID NOT NULL,
    source TEXT NOT NULL CHECK (source <> ''),
    text TEXT NOT NULL,
    published_at TIMESTAMPTZ NOT NULL,
    collected_at TIMESTAMPTZ NOT NULL CHECK (collected_at >= published_at),
    audience BIGINT NOT NULL CHECK (audience > 0),
    views BIGINT NOT NULL CHECK (views > 0),
    reactions BIGINT NOT NULL CHECK (reactions >= 0),
    comments BIGINT NOT NULL CHECK (comments >= 0),
    PRIMARY KEY (article_id, collected_at)
);
ALTER TABLE article_metric_snapshots ADD COLUMN IF NOT EXISTS post_url TEXT;
CREATE INDEX IF NOT EXISTS article_metric_snapshots_post_url_idx
    ON article_metric_snapshots (post_url) WHERE post_url IS NOT NULL;

-- The archive survives the age-based cleanup of the current articles.
CREATE OR REPLACE FUNCTION archive_article_counters() RETURNS trigger AS $$
BEGIN
    INSERT INTO article_metric_snapshots
        (article_id, resource_id, source, text, published_at, collected_at,
         audience, views, reactions, comments)
    SELECT NEW.article_id, s.resource_id, s.source, t.text, t.published_at,
           NEW.collected_at, NEW.audience, NEW.views, NEW.reactions, NEW.comments
    FROM article_text t JOIN article_sources s ON s.article_id = t.id
    WHERE t.id = NEW.article_id AND NEW.collected_at >= t.published_at
      AND NEW.audience > 0 AND NEW.views > 0 AND NEW.reactions >= 0 AND NEW.comments >= 0
    ON CONFLICT (article_id, collected_at) DO NOTHING;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER article_metrics_snapshot
    AFTER INSERT OR UPDATE OF collected_at ON article_metrics
    FOR EACH ROW EXECUTE FUNCTION archive_article_counters();

INSERT INTO article_metric_snapshots
    (article_id, resource_id, source, text, published_at, collected_at,
     audience, views, reactions, comments)
SELECT m.article_id, s.resource_id, s.source, t.text, t.published_at,
       m.collected_at, m.audience, m.views, m.reactions, m.comments
FROM article_metrics m JOIN article_text t ON t.id = m.article_id
JOIN article_sources s ON s.article_id = m.article_id
WHERE m.collected_at >= t.published_at
  AND m.audience > 0 AND m.views > 0 AND m.reactions >= 0 AND m.comments >= 0
ON CONFLICT (article_id, collected_at) DO NOTHING;
