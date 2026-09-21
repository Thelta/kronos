import os as _os

# Arrow's bundled allocator corrupts the Windows process heap when combined
# with this analyzer's native GPU runtimes. This must be selected before the
# first PyArrow import; package initialization precedes both supported CLI
# entrypoints and all kronos_analyzer submodules.
_os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from .cli import main
from .model_layers import (
    ArcFaceModelConfig,
    CharacterArcFaceLayer,
    Detection,
    OCRModelLayer,
    SkillArcFaceBatchOutput,
    SkillArcFaceLayer,
    YOLOModelConfig,
    YOLOModelLayer,
    BattleCostModelConfig,
    BattleCostModelLayer,
)
from .battle_cost_recognition import BattleCostAcceptancePolicy, CostBadgeROIConfig, CostDecision
from .raid_skill_store import RaidSkillEmbeddingStore
from .analysis_store import ANALYSIS_STORE_SCHEMA_VERSION, VideoAnalysisStore
from .analysis_normalization import normalize_analysis_database, upgrade_analysis_artifact
from .raid_boss_catalog import RaidBossDefinition, load_raid_boss_catalog, resolve_raid_boss
from .analysis_reader import (
    LoadedVideoAnalysis,
    aggregate_video_attempts,
    load_video_analysis,
)
from .season_database import SeasonBuildResult, SeasonVideoInput, build_season_database
from .skill_card_use_inference import (
    SkillCardUse,
    SkillCardUseInferenceConfig,
    SkillCardUseInferenceResult,
    infer_video_skill_card_uses_detailed,
    infer_video_skill_card_uses,
)
from .cost_correction import (
    CostCorrectionRules,
    CostObservation,
    ResolvedCostPoint,
    RosterCostContext,
    load_cost_correction_rules,
    resolve_scene_observation_costs,
    resolve_team_costs,
)
from .raid_skills import (
    RaidSkillAnalyzer,
    RaidSkillArtifactMetadata,
    RaidSkillFrameDetection,
    create_raid_skill_analyzer,
)
from .ort_runtime import (
    OrtRuntimeConfig,
    OrtSessionBinding,
    TensorRTShapeProfile,
    bind_ort_session,
    create_ort_session,
)
from .canonical_embedding_cache import (
    CanonicalEmbeddingCacheMetadata,
    CanonicalEmbeddingIndex,
    CanonicalEmbeddingRecord,
    build_canonical_embedding_cache,
    default_canonical_embedding_cache_path,
    load_canonical_embedding_cache,
)
from .character_prediction import (
    CharacterCardBatchPrediction,
    CharacterCardPrediction,
    CharacterCardPredictor,
)
from .character_recognition import (
    CharacterRecognitionConfig,
    CharacterRecognitionMatch,
    CharacterRecognitionResult,
    CharacterRecognizer,
)
from .skill_recognition import (
    SkillRecognitionConfig,
    SkillRecognitionMatch,
    SkillRecognitionResult,
    SkillRecognizer,
)
from .student_identity import (
    StudentIdentity,
    StudentIdentityResolution,
    StudentIdentityResolver,
    student_portrait_url,
)
from .thumbnail_roster import (
    ThumbnailPortraitCandidate,
    ThumbnailRecognitionMatch,
    ThumbnailRosterAnalyzer,
    ThumbnailRosterConfig,
    ThumbnailRosterResult,
    ThumbnailRosterSlot,
    ThumbnailTeam,
)
from .thumbnail_analysis import (
    THUMBNAIL_ANALYSIS_ARTIFACT_VERSION,
    ThumbnailAnalysisArtifact,
    ThumbnailAnalysisSlot,
    ThumbnailAnalysisTeam,
    build_thumbnail_analysis_artifact,
    read_thumbnail_analysis_artifact,
    write_thumbnail_analysis_artifact,
)

__all__ = [
    "ArcFaceModelConfig",
    "BattleCostAcceptancePolicy",
    "BattleCostModelConfig",
    "BattleCostModelLayer",
    "CharacterArcFaceLayer",
    "CharacterCardBatchPrediction",
    "CharacterCardPrediction",
    "CharacterCardPredictor",
    "CharacterRecognitionConfig",
    "CharacterRecognitionMatch",
    "CharacterRecognitionResult",
    "CharacterRecognizer",
    "CanonicalEmbeddingRecord",
    "Detection",
    "CostBadgeROIConfig",
    "CostDecision",
    "CostCorrectionRules",
    "CostObservation",
    "LoadedVideoAnalysis",
    "SeasonBuildResult",
    "SeasonVideoInput",
    "SkillCardUse",
    "SkillCardUseInferenceConfig",
    "ResolvedCostPoint",
    "RosterCostContext",
    "OCRModelLayer",
    "RaidSkillAnalyzer",
    "RaidBossDefinition",
    "RaidSkillArtifactMetadata",
    "RaidSkillEmbeddingStore",
    "VideoAnalysisStore",
    "ANALYSIS_STORE_SCHEMA_VERSION",
    "RaidSkillFrameDetection",
    "OrtRuntimeConfig",
    "OrtSessionBinding",
    "SkillArcFaceLayer",
    "SkillArcFaceBatchOutput",
    "CanonicalEmbeddingCacheMetadata",
    "CanonicalEmbeddingIndex",
    "SkillRecognitionConfig",
    "SkillRecognitionMatch",
    "SkillRecognitionResult",
    "SkillRecognizer",
    "StudentIdentity",
    "StudentIdentityResolution",
    "StudentIdentityResolver",
    "TensorRTShapeProfile",
    "ThumbnailPortraitCandidate",
    "ThumbnailRecognitionMatch",
    "ThumbnailRosterAnalyzer",
    "ThumbnailRosterConfig",
    "ThumbnailRosterResult",
    "ThumbnailRosterSlot",
    "ThumbnailTeam",
    "THUMBNAIL_ANALYSIS_ARTIFACT_VERSION",
    "ThumbnailAnalysisArtifact",
    "ThumbnailAnalysisSlot",
    "ThumbnailAnalysisTeam",
    "YOLOModelConfig",
    "YOLOModelLayer",
    "bind_ort_session",
    "build_canonical_embedding_cache",
    "aggregate_video_attempts",
    "build_season_database",
    "create_ort_session",
    "create_raid_skill_analyzer",
    "default_canonical_embedding_cache_path",
    "load_canonical_embedding_cache",
    "load_video_analysis",
    "load_cost_correction_rules",
    "load_raid_boss_catalog",
    "normalize_analysis_database",
    "resolve_raid_boss",
    "student_portrait_url",
    "build_thumbnail_analysis_artifact",
    "read_thumbnail_analysis_artifact",
    "write_thumbnail_analysis_artifact",
    "upgrade_analysis_artifact",
    "infer_video_skill_card_uses",
    "infer_video_skill_card_uses_detailed",
    "SkillCardUseInferenceResult",
    "resolve_scene_observation_costs",
    "resolve_team_costs",
    "main",
]
