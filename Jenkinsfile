#!groovy
// Override the default shared library branch with <branch>
//@Library('jenkins-build-shared@<branch>') _  // don't forget the underscore

// This pipeline's code is in https://github.com/the-mama-ai/jenkins-build-shared
containerAppMake(
    jenkinsAgentLabel: 'coolhousing',
    timeout: 3,
    remoteCache: true,
    dockerfile: 'litellm/deploy/docker/Dockerfile',
    // podman reads only <context>/.dockerignore, not the Dockerfile.dockerignore next to the Dockerfile
    dockerArgs: ['--ignorefile', 'litellm/deploy/docker/Dockerfile.dockerignore'],
    // upstream CI validates the code, and the Dockerfile has no ci-validation stage
    bypassValidation: true,
    // 'mama' is this fork's integration branch, which the library doesn't publish by default
    forcePublish: env.BRANCH_NAME == 'mama',
)
