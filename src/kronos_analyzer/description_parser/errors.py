class GemmaTeamError(Exception):
    error_code = "gemma_team_error"
    exit_code = 1


class ConfigurationError(GemmaTeamError):
    error_code = "configuration_error"
    exit_code = 2


class BackendError(GemmaTeamError):
    error_code = "backend_error"
    exit_code = 3


class ExtractionError(GemmaTeamError):
    error_code = "extraction_error"
    exit_code = 4
