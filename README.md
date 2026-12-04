A Data-Driven Approach to Energy Forecasting, Anomaly Monitoring and Optimization..

## Run ingestion

From the clone, using Python 3.12:

```sh
python -m pip install -e .
python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage ingestion
```

Once public reads are approved and enabled, the repository's built-in Supabase URL
and publishable key are sufficient. No account or `.env` file is needed. The
pipeline uses its existing local cache on repeat runs. The full command is
currently blocked by the live access policies; it also requires a carbon dataset
cleared for public redistribution.

### Dataset sources

- **Honda:** Castellani et al., [Dryad dataset](https://doi.org/10.5061/dryad.73n5tb363),
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The bucket contains
  the project's selected research files from this dataset.
- **Electricity prices:** [Bundesnetzagentur | SMARD.de](https://www.smard.de/home/datennutzung),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The table is a subset
  of hourly day-ahead prices, with timestamps in UTC and prices converted from
  EUR/MWh to EUR/kWh. SMARD notes an ongoing review of wholesale-price licensing.
- **Carbon:** The annual [Agora Energiewende Agorameter](https://www.agora-energiewende.org/data-tools/agorameter/)
  replacement is not deployed. A license permitting public redistribution of
  that series has not been verified. Do not enable its public policy until the
  exact series being served is cleared.

### Supabase SQL for maintainer review (not applied)

The first transaction would enable only SMARD prices and Honda research files.
Keep the Honda bucket private: the Storage SELECT policy controls listing and
downloads for the `anon` role. Existing authenticated reader policies and
administrative credentials remain unchanged. Do not put unrelated files in this
bucket.

```sql
BEGIN;

ALTER TABLE public.electricity_prices ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.carbon_intensity ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.electricity_prices, public.carbon_intensity FROM PUBLIC, anon;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER
  ON TABLE public.electricity_prices, public.carbon_intensity FROM authenticated;
GRANT SELECT ON TABLE public.electricity_prices TO anon;
CREATE POLICY recruiter_read_electricity_prices ON public.electricity_prices
  FOR SELECT TO anon USING (true);

REVOKE INSERT, UPDATE, DELETE ON TABLE storage.objects, storage.buckets FROM PUBLIC, anon;
CREATE POLICY recruiter_read_honda ON storage.objects
  FOR SELECT TO anon USING (bucket_id = 'honda-data');

COMMIT;
```

Review separately; **do not run until the carbon series being served has a
verified redistribution license and public access has been approved**:

```sql
BEGIN;
GRANT SELECT ON TABLE public.carbon_intensity TO anon;
CREATE POLICY recruiter_read_carbon_intensity ON public.carbon_intensity
  FOR SELECT TO anon USING (true);
COMMIT;
```

Administrator upload credentials belong only in the ignored project-root `.env`.
The existing uploaders do not grant anonymous access or change bucket visibility.
After policy approval and rollout, verify anonymous reads with
`python scripts/test_cloud_connection.py` before sharing the clone instructions.
