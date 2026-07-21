fn main() -> Result<(), Box<dyn std::error::Error>> {
    // tells tonic to compile proto file into rust code
    tonic_build::compile_protos("proto/inference.proto")?;
    Ok(())
}
