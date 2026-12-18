# Lityx parser fix: indexed assignment

The statement parser previously classified any identifier followed by `[` as a possible named array type. That misclassified expressions such as `brick_alive[i] = 0;` as declarations and then expected a variable name.

`starts_type()` now recognizes a named array type only when the brackets are empty (`SomeType[] variable`). Indexed expressions (`name[index]`) are parsed as expressions and can flow through the existing `Stmt::Assign` and LLVM array assignment implementation.

Supported assignment operators are handled by the existing assignment AST/codegen path: `=`, `+=`, `-=`, `*=`, `/=`, and `%=`.

Validation: ZIP and VSIX archive integrity checked. Rust compilation and execution tests could not be run because Cargo/Rust are not installed in this environment.
