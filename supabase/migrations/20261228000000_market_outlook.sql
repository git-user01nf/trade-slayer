-- Trade Slayer schema: market_outlook + permissions
create table if not exists public.market_outlook (
  id bigserial primary key,
  created_at timestamptz not null default now(),
  scope text not null,
  symbol text not null default 'GOLD',
  trade_date text,
  week_start text,
  bias text,
  confidence numeric,
  expected_range_low numeric,
  expected_range_high numeric,
  key_levels jsonb default '[]'::jsonb,
  news_events jsonb default '[]'::jsonb,
  news_direction text,
  news_analysis text,
  summary text,
  factors jsonb default '[]'::jsonb,
  model_version text
);

grant usage on schema public to anon, authenticated, service_role;
grant select, insert, update, delete on table public.market_outlook to anon, authenticated, service_role;
grant usage, select on sequence public.market_outlook_id_seq to anon, authenticated, service_role;
