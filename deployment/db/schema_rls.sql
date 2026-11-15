-- ==============================================================================
-- Plant Disease Detection Platform: PostgreSQL & Supabase Database Schema
-- Enforces Principle 2 of Vibe Coding Security: Row Level Security (RLS)
-- ==============================================================================

-- 1. Create Diagnostics Record Table
CREATE TABLE IF NOT EXISTS public.diagnoses (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES auth.users(id) ON DELETE CASCADE,
    tenant_id UUID DEFAULT gen_random_uuid(),
    session_id TEXT NOT NULL,
    image_sha256 CHAR(64) NOT NULL,
    crop_predicted VARCHAR(50) NOT NULL,
    crop_confidence NUMERIC(5, 4) NOT NULL CHECK (crop_confidence >= 0.0 AND crop_confidence <= 1.0),
    disease_predicted VARCHAR(100) NOT NULL,
    disease_confidence NUMERIC(5, 4) NOT NULL CHECK (disease_confidence >= 0.0 AND disease_confidence <= 1.0),
    is_ood BOOLEAN DEFAULT FALSE,
    ood_free_energy NUMERIC(8, 4),
    entropy NUMERIC(8, 4),
    taxonomy_status VARCHAR(50) DEFAULT 'VERIFIED',
    botanical_critic_verdict TEXT,
    treatment_recommendation JSONB,
    agent_audit_trail JSONB NOT NULL DEFAULT '[]'::jsonb,
    client_ip_hash CHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT timezone('utc'::text, now()),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT timezone('utc'::text, now())
);

-- 2. Performance & Security Indexes
CREATE INDEX IF NOT EXISTS idx_diagnoses_user_created ON public.diagnoses(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_diagnoses_tenant ON public.diagnoses(tenant_id);
CREATE INDEX IF NOT EXISTS idx_diagnoses_image_hash ON public.diagnoses(image_sha256);
CREATE INDEX IF NOT EXISTS idx_diagnoses_crop_disease ON public.diagnoses(crop_predicted, disease_predicted);

-- ==============================================================================
-- 3. ENABLE ROW LEVEL SECURITY (Mandatory: Zero Unrestricted Table Access)
-- ==============================================================================
ALTER TABLE public.diagnoses ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.diagnoses FORCE ROW LEVEL SECURITY;

-- 4. Policy 1: Authenticated User Isolation (SELECT only own records)
CREATE POLICY diagnoses_select_own ON public.diagnoses
    FOR SELECT
    TO authenticated
    USING (
        auth.uid() = user_id
    );

-- 5. Policy 2: Authenticated User Creation (INSERT with strict user_id stamp)
CREATE POLICY diagnoses_insert_own ON public.diagnoses
    FOR INSERT
    TO authenticated
    WITH CHECK (
        auth.uid() = user_id
    );

-- 6. Policy 3: Authenticated User Mutation (UPDATE only own records)
CREATE POLICY diagnoses_update_own ON public.diagnoses
    FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

-- 7. Policy 4: Authenticated User Deletion (DELETE only own records)
CREATE POLICY diagnoses_delete_own ON public.diagnoses
    FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

-- 8. Policy 5: Backend Service Role (Bypass for API server background sync)
CREATE POLICY diagnoses_service_role_all ON public.diagnoses
    FOR ALL
    TO service_role
    USING (true)
    WITH CHECK (true);

-- 9. Automatic Timestamp Maintenance Trigger
CREATE OR REPLACE FUNCTION public.handle_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = timezone('utc'::text, now());
    RETURN NEW;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

DROP TRIGGER IF EXISTS trigger_diagnoses_updated_at ON public.diagnoses;
CREATE TRIGGER trigger_diagnoses_updated_at
    BEFORE UPDATE ON public.diagnoses
    FOR EACH ROW
    EXECUTE FUNCTION public.handle_updated_at();

-- Comment Documentation
COMMENT ON TABLE public.diagnoses IS 'Multi-Agent Plant Pathology Diagnosis audit trail with enforced Row-Level Security (RLS).';
COMMENT ON COLUMN public.diagnoses.agent_audit_trail IS 'Structured multi-agent consensus log (SecuritySentinel, OODDetector, TaxonomyGuard, BotanicalCritic, SafetyRAG).';
